"""Leakage-aware walk-forward comparison for 15m Indian index direction.

Compares Logistic Regression, Random Forest and HistGradientBoosting against
majority-class and last-return baselines. Features use information available
at or before candle t; target is Close[t+horizon] > Close[t].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from data_fetcher import get_intraday_data, normalize_symbol

MARKETS = {
    "NIFTY 50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}

FEATURES = [
    "ema_gap_5", "ema_gap_10", "ema_gap_20", "ema_gap_50",
    "return_1", "return_2", "return_4", "return_8", "volatility_8",
    "rsi_14", "macd_pct", "macd_signal_gap", "atr_pct",
    "candle_body_pct", "close_location",
]
MODEL_NAMES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def build_frame(data: pd.DataFrame, horizon: int = 4) -> pd.DataFrame:
    """Build causal features and forward direction label; volume is excluded."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 candle")
    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"OHLC data missing columns: {sorted(missing)}")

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
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi_14"] = (100 - 100 / (1 + rs)).fillna(50.0)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["macd_pct"] = macd / c
    x["macd_signal_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    prev_close = c.shift(1)
    tr = pd.concat([h - l, (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    x["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    candle_range = (h - l).replace(0, np.nan)
    x["candle_body_pct"] = (c - x["Open"]) / c
    x["close_location"] = ((c - l) / candle_range).fillna(0.5)

    future_return = c.shift(-horizon) / c - 1.0
    frame = x[FEATURES].replace([np.inf, -np.inf], np.nan).copy()
    frame["target"] = (future_return > 0).astype("int8")
    frame["future_return"] = future_return
    # The final horizon rows have no future label and must not enter evaluation.
    frame = frame.iloc[:-horizon]
    frame = frame.dropna(subset=FEATURES + ["future_return"])
    if frame.empty:
        raise ValueError("No usable rows after feature construction; check candle history")
    return frame


def build_models(random_state: int = 42):
    """Create fresh estimators for each fold; no state is shared across folds."""
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state
        )),
    ])
    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    # Imputation is fit on training rows only. HGB is fit separately below so
    # balanced sample weights can be computed from the training labels only.
    hgb_imputer = SimpleImputer(strategy="median")
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=random_state,
    )
    return {
        "logistic_regression": logistic,
        "random_forest": random_forest,
        "hist_gradient_boosting": (hgb_imputer, hgb),
    }


def _metric_pack(y_true, y_pred):
    return {
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "balanced_accuracy_pct": round(float(balanced_accuracy_score(y_true, y_pred) * 100), 2),
        "precision_up": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_up": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_up": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def _binary_distribution(values):
    """Diagnostic counts/rates for binary labels or predictions."""
    arr = np.asarray(values, dtype=int)
    total = int(len(arr))
    positives = int(arr.sum())
    negatives = total - positives
    positive_pct = positives / total * 100 if total else None
    warnings = []
    if total and (positives == 0 or negatives == 0):
        warnings.append("All rows are assigned to one class; inspect class/prediction collapse.")
    return {
        "rows": total,
        "up_count": positives,
        "down_count": negatives,
        "up_rate_pct": round(positive_pct, 2) if positive_pct is not None else None,
        "warnings": warnings,
    }


def walk_forward_compare(frame: pd.DataFrame, horizon=4, folds=5, min_train=300, random_state=42):
    """Expanding folds; purge/embargo horizon rows before each test fold."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    n = len(frame)
    test_size = max(40, n // (folds + 2))
    first_test = n - folds * test_size
    if first_test - horizon < min_train:
        raise ValueError(
            f"Not enough rows for {folds} folds: {n} usable rows; "
            f"need roughly {min_train + horizon + folds * test_size}. "
            "Try fewer folds or more historical data."
        )

    fold_rows = []
    pooled = {name: {"y": [], "pred": []} for name in MODEL_NAMES}
    pooled["majority_baseline"] = {"y": [], "pred": []}
    pooled["last_return_baseline"] = {"y": [], "pred": []}

    for fold_idx in range(folds):
        test_start = first_test + fold_idx * test_size
        test_end = min(test_start + test_size, n)
        # train is exclusive at train_end. This leaves at least horizon rows
        # between the final training label's future candle and test_start.
        train_end = test_start - horizon
        train, test = frame.iloc[:train_end], frame.iloc[test_start:test_end]
        if len(train) < min_train or len(test) < 20:
            raise ValueError(f"Fold {fold_idx + 1} too small: train={len(train)}, test={len(test)}")

        X_train, y_train = train[FEATURES], train["target"].astype(int)
        X_test, y_test = test[FEATURES], test["target"].astype(int)
        if y_train.nunique() < 2:
            raise ValueError(f"Fold {fold_idx + 1}: training labels contain only one class")

        predictions = {}
        for name, model in build_models(random_state).items():
            if name == "hist_gradient_boosting":
                imputer, estimator = model
                # Imputer and class weights are learned using training fold only.
                xtr = imputer.fit_transform(X_train)
                xte = imputer.transform(X_test)
                weights = compute_sample_weight(class_weight="balanced", y=y_train)
                estimator.fit(xtr, y_train, sample_weight=weights)
                predictions[name] = estimator.predict(xte)
            else:
                model.fit(X_train, y_train)
                predictions[name] = model.predict(X_test)

        majority_class = int(y_train.mean() >= 0.5)
        predictions["majority_baseline"] = np.full(len(test), majority_class, dtype="int8")
        predictions["last_return_baseline"] = (test["return_1"].to_numpy() > 0).astype("int8")

        model_metrics = {}
        model_diagnostics = {}
        for name, pred in predictions.items():
            model_metrics[name] = _metric_pack(y_test, pred)
            model_diagnostics[name] = {
                "prediction_distribution": _binary_distribution(pred),
                "test_target_balance": _binary_distribution(y_test),
                "prediction_minus_actual_up_rate_pct_points": round(
                    float(np.mean(pred) - np.mean(y_test)) * 100, 2
                ),
            }
            pooled[name]["y"].extend(y_test.tolist())
            pooled[name]["pred"].extend(np.asarray(pred, dtype="int8").tolist())

        fold_rows.append({
            "fold": fold_idx + 1,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_end": str(train.index[-1]),
            "test_start": str(test.index[0]),
            "test_end": str(test.index[-1]),
            "positive_test_rate_pct": round(float(y_test.mean() * 100), 2),
            "train_target_balance": _binary_distribution(y_train),
            "test_target_balance": _binary_distribution(y_test),
            "model_diagnostics": model_diagnostics,
            "models": model_metrics,
        })

    mean_metrics = {}
    pooled_metrics = {}
    for name in pooled:
        mean_metrics[name] = {
            metric: round(float(np.mean([f["models"][name][metric] for f in fold_rows])), 2 if metric.endswith("pct") else 4)
            for metric in ("accuracy_pct", "balanced_accuracy_pct", "precision_up", "recall_up", "f1_up")
        }
        pooled_metrics[name] = _metric_pack(pooled[name]["y"], pooled[name]["pred"])

    return {
        "folds": fold_rows,
        "mean_fold_metrics": mean_metrics,
        "pooled_out_of_fold_metrics": pooled_metrics,
        "diagnostic_policy": "Prediction/class-balance diagnostics only; estimators, features and split methodology are unchanged.",
        "evaluation": "expanding chronological walk-forward",
        "embargo_candles": int(horizon),
        "feature_columns": FEATURES,
        "volume_feature": "excluded; prior Yahoo index feed report showed 0% volume availability",
        "notes": [
            "All feature values use candle t or earlier; target uses Close[t+horizon].",
            "Imputer, scaler and estimators are fitted separately inside each training fold only.",
            "An embargo of horizon candles is applied before each test fold to reduce overlapping-label leakage.",
            "No transaction costs, slippage or trade-entry rules are included; these are directional classification metrics, not strategy returns.",
            "Per-fold diagnostics include train/test class balance, model prediction balance and one-class prediction warnings.",
            "Compare pooled out-of-fold metrics and fold consistency; do not select a model from accuracy alone.",
        ],
    }


def run_all(period="60d", interval="15m", horizon=4, folds=5, min_rows=300, random_state=42):
    results = {}
    for market, symbol in MARKETS.items():
        try:
            data = get_intraday_data(symbol, interval=interval, period=period, min_rows=min_rows)
            frame = build_frame(data, horizon=horizon)
            metrics = walk_forward_compare(
                frame, horizon=horizon, folds=folds, min_train=min_rows, random_state=random_state
            )
            metrics.update({
                "market": market,
                "symbol": normalize_symbol(symbol),
                "provider": "Yahoo Finance via yfinance",
                "interval": interval,
                "horizon_candles": int(horizon),
                "horizon_minutes": int(horizon * 15) if interval == "15m" else None,
                "raw_candles": int(len(data)),
                "usable_rows": int(len(frame)),
                "data_start": str(data.index[0]),
                "data_end": str(data.index[-1]),
            })
            results[market] = metrics
        except Exception as exc:
            results[market] = {
                "market": market,
                "symbol": symbol,
                "interval": interval,
                "error": str(exc),
                "note": "No comparison metrics were calculated for this market.",
            }
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare Logistic Regression, Random Forest and HistGradientBoosting using walk-forward testing."
    )
    parser.add_argument("--period", default="60d")
    parser.add_argument("--interval", default="15m", choices=["15m"])
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-rows", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", default="tree_model_comparison_15m.json")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be >= 1")
    if args.folds < 2:
        parser.error("--folds must be >= 2")

    results = run_all(
        period=args.period,
        interval=args.interval,
        horizon=args.horizon,
        folds=args.folds,
        min_rows=args.min_rows,
        random_state=args.random_state,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved report: {out.resolve()}")


if __name__ == "__main__":
    main()
