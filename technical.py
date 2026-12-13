"""Daily swing indicators and a selective trend-pullback signal engine.
Signals are generated only from completed daily candles; no future data is used.
"""
import numpy as np
import pandas as pd
from config import ATR_PERIOD, ADX_TREND_THRESHOLD

def add_indicators(df):
    x = df.copy()
    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(x.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    if "Volume" not in x.columns:
        x["Volume"] = 0.0
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    close, high, low = x["Close"], x["High"], x["Low"]
    x["SMA_20"] = close.rolling(20, min_periods=20).mean()
    x["SMA_50"] = close.rolling(50, min_periods=50).mean()
    x["SMA_200"] = close.rolling(200, min_periods=200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = 100 - 100 / (1 + rs)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACD_SIGNAL"] = x["MACD"].ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.ewm(alpha=1/ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean()

    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=x.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=x.index)
    atr_adx = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_adx.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_adx.replace(0, np.nan)
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    x["PLUS_DI"], x["MINUS_DI"] = plus_di, minus_di
    x["ADX"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["VOLUME_SMA_20"] = x["Volume"].rolling(20, min_periods=1).mean()
    # Pullback proximity is measured using ATR to scale across indices.
    x["DISTANCE_SMA20_ATR"] = (close - x["SMA_20"]) / x["ATR"].replace(0, np.nan)
    return x

def get_signal_from_row(row):
    """Return BUY/SELL/HOLD using trend + pullback + momentum confirmation."""
    required = ["Close", "SMA_20", "SMA_50", "SMA_200", "RSI", "MACD",
                "MACD_SIGNAL", "ADX", "PLUS_DI", "MINUS_DI", "ATR",
                "DISTANCE_SMA20_ATR"]
    if any(k not in row or pd.isna(row[k]) for k in required):
        return "HOLD"

    p = float(row["Close"])
    sma20, sma50, sma200 = map(float, (row["SMA_20"], row["SMA_50"], row["SMA_200"]))
    rsi, adx, atr = float(row["RSI"]), float(row["ADX"]), float(row["ATR"])
    dist = float(row["DISTANCE_SMA20_ATR"])
    if atr <= 0 or not (ADX_TREND_THRESHOLD <= adx <= 45):
        return "HOLD"

    # Avoid chasing extended candles: close must be near the 20-day mean.
    near_mean = -0.35 <= dist <= 0.65
    bullish_trend = p > sma200 and sma50 > sma200 and sma20 > sma50
    bearish_trend = p < sma200 and sma50 < sma200 and sma20 < sma50

    buy = (bullish_trend and near_mean and 48 <= rsi <= 63
           and row["MACD"] > row["MACD_SIGNAL"]
           and row["PLUS_DI"] > row["MINUS_DI"])
    sell = (bearish_trend and near_mean and 37 <= rsi <= 52
            and row["MACD"] < row["MACD_SIGNAL"]
            and row["MINUS_DI"] > row["PLUS_DI"])
    if buy:
        return "BUY"
    if sell:
        return "SELL"
    return "HOLD"

def get_technical_signal(df):
    x = add_indicators(df).dropna()
    if x.empty:
        return "HOLD"
    signal = get_signal_from_row(x.iloc[-1])
    return {"BUY": "STRONG BUY", "SELL": "STRONG SELL"}.get(signal, "HOLD")

def calculate_adx(df, period=14):
    x = add_indicators(df)
    return float(x["ADX"].iloc[-1]) if len(x) and pd.notna(x["ADX"].iloc[-1]) else float("nan")
