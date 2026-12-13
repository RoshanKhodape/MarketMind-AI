"""Live 15m calibrated probability inference for MarketMind AI.

NIFTY 50/SENSEX: RandomForest trained on an early chronological slice and
Platt-calibrated on a later disjoint slice. BANKNIFTY: calibrated last-return
baseline, matching the current validated research design. No test labels are
used at inference. This is a research signal, not a profitability claim.
"""
from __future__ import annotations
import threading
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from data_fetcher import get_intraday_data
from tree_model_comparison import FEATURES, build_frame
from intraday_risk import build_risk_levels
from intraday_config import (
    MARKET_SYMBOLS, INTERVAL, PERIOD, HORIZON_CANDLES, MIN_ROWS,
    BUY_THRESHOLD, SELL_THRESHOLD, CALIBRATION_FIT_FRACTION,
    MIN_CALIBRATION_ROWS, RANDOM_STATE, RF_ESTIMATORS,
)

_RF_MARKETS = {"NIFTY 50", "SENSEX"}
_MODEL_CACHE: dict[str, tuple[str, object, object]] = {}
_CACHE_LOCK = threading.Lock()


def _logit(values):
    p = np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _fit_calibrator(raw, y):
    y = np.asarray(y, dtype=int)
    raw = np.asarray(raw, dtype=float)
    if len(np.unique(y)) < 2:
        # Explicitly marked fallback; constant prior, not a confident prediction.
        return {"kind": "smoothed_prevalence_fallback", "constant": float((y.sum() + 1) / (len(y) + 2))}
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(_logit(raw), y)
    return {"kind": "platt_logistic", "model": model}


def _apply_calibrator(cal, raw):
    if cal["kind"] == "platt_logistic":
        return cal["model"].predict_proba(_logit([raw]))[0, 1]
    return float(cal["constant"])


def _make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=RF_ESTIMATORS, max_depth=6, min_samples_split=20,
            min_samples_leaf=10, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def _feature_row(data: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact causal feature definitions used by build_frame."""
    x = data.copy()
    c, h, l = x["Close"], x["High"], x["Low"]
    for span in (5, 10, 20, 50):
        ema = c.ewm(span=span, adjust=False, min_periods=span).mean()
        x[f"ema_gap_{span}"] = c / ema - 1.0
    ret = c.pct_change()
    x["return_1"] = ret
    for n in (2, 4, 8):
        x[f"return_{n}"] = c.pct_change(n)
    x["volatility_8"] = ret.rolling(8, min_periods=8).std()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi_14"] = (100 - 100 / (1 + rs)).fillna(50.0)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["macd_pct"] = macd / c
    x["macd_signal_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr_pct"] = atr / c
    candle_range = (h-l).replace(0, np.nan)
    x["candle_body_pct"] = (c - x["Open"]) / c
    x["close_location"] = ((c-l) / candle_range).fillna(0.5)
    return x[FEATURES].replace([np.inf, -np.inf], np.nan).dropna().tail(1)


def _remove_incomplete_candle(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    idx = data.index
    latest = idx[-1]
    try:
        now = pd.Timestamp.now(tz=latest.tz) if latest.tz is not None else pd.Timestamp.now()
    except Exception:
        return data
    # Yahoo timestamps denote candle start; never use a still-forming 15m bar.
    if now < latest + pd.Timedelta(minutes=15):
        return data.iloc[:-1]
    return data


def _fit_or_get(market: str, frame: pd.DataFrame, latest_timestamp: str):
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(market)
        if cached and cached[0] == latest_timestamp:
            return cached[1], cached[2]

        n = len(frame)
        fit_end = int(n * CALIBRATION_FIT_FRACTION)
        cal_start = fit_end + HORIZON_CANDLES
        fit = frame.iloc[:fit_end]
        cal = frame.iloc[cal_start:]
        if len(fit) < 150 or len(cal) < MIN_CALIBRATION_ROWS:
            raise ValueError(
                f"Insufficient chronological training/calibration rows for {market}: "
                f"fit={len(fit)}, calibration={len(cal)}."
            )
        y_fit = fit["target"].astype(int).to_numpy()
        y_cal = cal["target"].astype(int).to_numpy()
        if len(np.unique(y_fit)) < 2:
            raise ValueError(f"Training data for {market} contains only one class; refusing to emit a signal.")

        if market in _RF_MARKETS:
            estimator = _make_model()
            estimator.fit(fit[FEATURES], y_fit)
            raw_cal = estimator.predict_proba(cal[FEATURES])[:, 1]
            model_pack = {"kind": "random_forest", "estimator": estimator}
        else:
            raw_cal = (cal["return_1"].to_numpy() > 0).astype(float)
            model_pack = {"kind": "last_return_baseline", "estimator": None}
        calibrator = _fit_calibrator(raw_cal, y_cal)
        _MODEL_CACHE[market] = (latest_timestamp, model_pack, calibrator)
        return model_pack, calibrator


def analyze_market(market: str) -> dict:
    if market not in MARKET_SYMBOLS:
        raise ValueError("Unsupported market selection.")
    raw = get_intraday_data(MARKET_SYMBOLS[market], interval=INTERVAL, period=PERIOD, min_rows=MIN_ROWS)
    raw = _remove_incomplete_candle(raw)
    if len(raw) < MIN_ROWS:
        raise ValueError(f"Only {len(raw)} completed 15m candles available for {market}; need {MIN_ROWS}.")

    frame = build_frame(raw, horizon=HORIZON_CANDLES)
    latest_features = _feature_row(raw)
    if latest_features.empty:
        raise ValueError("Could not construct latest 15m feature row.")
    latest_ts = str(raw.index[-1])
    model_pack, calibrator = _fit_or_get(market, frame, latest_ts)

    if model_pack["kind"] == "random_forest":
        raw_probability = float(model_pack["estimator"].predict_proba(latest_features[FEATURES])[:, 1][0])
    else:
        raw_probability = float(raw["Close"].pct_change().iloc[-1] > 0)
    probability_up = float(np.clip(_apply_calibrator(calibrator, raw_probability), 0.0, 1.0))
    probability_down = 1.0 - probability_up
    if probability_up >= BUY_THRESHOLD:
        signal = "BUY"
    elif probability_up <= SELL_THRESHOLD:
        signal = "SELL"
    else:
        signal = "NO TRADE"

    close = raw["Close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - 100 / (1 + rs)
    rsi_series = rsi_series.mask((loss == 0) & (gain > 0), 100).mask((gain == 0) & (loss > 0), 0).fillna(50)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_hist = macd_line - macd_line.ewm(span=9, adjust=False).mean()
    atr_pct = float(latest_features["atr_pct"].iloc[-1])
    atr = atr_pct * float(close.iloc[-1])

    chart = []
    ema20_series = close.ewm(span=20, adjust=False).mean()
    ema50_series = close.ewm(span=50, adjust=False).mean()
    for ts, row in raw.tail(100).iterrows():
        chart.append({
            "time": int(ts.timestamp()),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            "ema20": round(float(ema20_series.loc[ts]), 2),
            "ema50": round(float(ema50_series.loc[ts]), 2),
            "rsi": round(float(rsi_series.loc[ts]), 2),
            "macd": round(float(macd_hist.loc[ts]), 4),
        })
    recent_range = raw.tail(50)
    support = float(recent_range["Low"].min())
    resistance = float(recent_range["High"].max())

    risk = build_risk_levels(raw, float(close.iloc[-1]), signal)
    return {
        "market": market,
        "symbol": MARKET_SYMBOLS[market],
        "price": round(float(close.iloc[-1]), 2),
        "signal": signal,
        "probability_up": round(probability_up * 100, 2),
        "probability_down": round(probability_down * 100, 2),
        "buy_threshold": BUY_THRESHOLD * 100,
        "sell_threshold": SELL_THRESHOLD * 100,
        "timeframe": INTERVAL,
        "prediction_horizon_candles": HORIZON_CANDLES,
        "model": model_pack["kind"],
        "calibration": calibrator["kind"],
        "rsi": round(float(rsi_series.iloc[-1]), 2),
        "ema20": round(float(ema20), 2),
        "ema50": round(float(ema50), 2),
        "macd_histogram": round(float(macd_hist.iloc[-1]), 4),
        "atr": round(atr, 2),
        "support": round(support, 2),
        "resistance": round(resistance, 2),
        "last_candle_time": latest_ts,
        "chart": chart,
        "risk": risk,
        "data_provider": "Yahoo Finance via yfinance; may be delayed and is not exchange-licensed real-time data.",
        "signal_note": "Research signal only. Signal hit rate is not strategy profitability.",
    }
