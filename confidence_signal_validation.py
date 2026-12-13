"""Leakage-aware calibrated confidence signals for MarketMind AI (15m, 4 bars).

NIFTY 50 / SENSEX: RandomForest + chronological Platt calibration.
BANKNIFTY: last-return baseline + chronological logistic calibration fallback.
Outer walk-forward test folds are never used to fit models/calibrators.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from data_fetcher import get_intraday_data, normalize_symbol
from tree_model_comparison import MARKETS, FEATURES, build_frame

RF_MARKETS = {"NIFTY 50", "SENSEX"}
BANK_MARKET = "BANKNIFTY"
BUY_THRESHOLD = 0.60
SELL_THRESHOLD = 0.40


def _safe_logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _fit_probability_calibrator(raw_cal, y_cal):
    """Fit Platt scaling on a later, disjoint chronological calibration slice."""
    y = np.asarray(y_cal, dtype=int)
    if len(np.unique(y)) == 2:
        cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        cal.fit(_safe_logit(raw_cal), y)
        return {"kind": "platt_logistic", "model": cal}
    # Rare small-sample fallback: smoothed constant prevalence, never test labels.
    prevalence = (float(y.sum()) + 1.0) / (len(y) + 2.0)
    return {"kind": "smoothed_prevalence_fallback", "constant": prevalence}


def _apply_calibrator(calibrator, raw):
    raw = np.asarray(raw, dtype=float)
    if calibrator["kind"] == "platt_logistic":
        return calibrator["model"].predict_proba(_safe_logit(raw))[:, 1]
    return np.full(len(raw), calibrator["constant"], dtype=float)


def _make_rf(random_state=42):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=500, max_depth=6, min_samples_split=20,
            min_samples_leaf=10, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=random_state,
        )),
    ])


def _signal(prob_up):
    if prob_up >= BUY_THRESHOLD:
        return "BUY"
    if prob_up <= SELL_THRESHOLD:
        return "SELL"
    return "NO TRADE"


def _ece(y, p, bins=10):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = len(y)
    value = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            value += mask.sum() / total * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value)


def _metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    signals = np.array([_signal(v) for v in p])
    traded = signals != "NO TRADE"
    trade_direction = (signals[traded] == "BUY").astype(int)
    traded_y = y[traded]
    hit_rate = float((trade_direction == traded_y).mean()) if traded.sum() else None
    return {
        "direction_accuracy_at_0_50_pct": round(float(accuracy_score(y, pred) * 100), 2),
        "balanced_accuracy_at_0_50_pct": round(float(balanced_accuracy_score(y, pred) * 100), 2),
        "precision_up_at_0_50": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_up_at_0_50": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_up_at_0_50": round(float(f1_score(y, pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y, p)), 5),
        "expected_calibration_error_10_bins": round(_ece(y, p), 5),
        "buy_signals": int((signals == "BUY").sum()),
        "sell_signals": int((signals == "SELL").sum()),
        "no_trade_signals": int((signals == "NO TRADE").sum()),
        "signal_coverage_pct": round(float(traded.mean() * 100), 2),
        "trade_direction_hit_rate_pct": round(hit_rate * 100, 2) if hit_rate is not None else None,
    }


def _class_balance(y):
    """Return class counts/rates for a diagnostic slice."""
    y = np.asarray(y, dtype=int)
    total = int(len(y))
    up = int(y.sum())
    down = total - up
    return {
        "rows": total,
        "up_count": up,
        "down_count": down,
        "up_rate_pct": round(up / total * 100, 2) if total else None,
        "down_rate_pct": round(down / total * 100, 2) if total else None,
    }


def _probability_stats(values):
    """Compact distribution summary; no model state is changed."""
    p = np.asarray(values, dtype=float)
    if not len(p):
        return {"rows": 0}
    return {
        "rows": int(len(p)),
        "mean_pct": round(float(np.mean(p) * 100), 4),
        "std_pct_points": round(float(np.std(p, ddof=0) * 100), 4),
        "min_pct": round(float(np.min(p) * 100), 4),
        "q10_pct": round(float(np.quantile(p, 0.10) * 100), 4),
        "median_pct": round(float(np.median(p) * 100), 4),
        "q90_pct": round(float(np.quantile(p, 0.90) * 100), 4),
        "max_pct": round(float(np.max(p) * 100), 4),
        "unique_values_4dp": int(pd.Series(p).round(4).nunique()),
    }


def _calibration_diagnostics(calibrator, raw_cal, y_cal, raw_test, prob_test):
    """Describe calibration behavior without changing calibration or predictions."""
    raw_cal = np.asarray(raw_cal, dtype=float)
    raw_test = np.asarray(raw_test, dtype=float)
    prob_test = np.asarray(prob_test, dtype=float)
    report = {
        "method": calibrator["kind"],
        "calibration_target_balance": _class_balance(y_cal),
        "raw_calibration_probability": _probability_stats(raw_cal),
        "raw_test_probability": _probability_stats(raw_test),
        "calibrated_test_probability": _probability_stats(prob_test),
        "raw_to_calibrated_test_std_ratio": None,
        "calibration_slope": None,
        "calibration_intercept": None,
        "warnings": [],
    }
    raw_std = float(np.std(raw_test, ddof=0)) if len(raw_test) else 0.0
    calibrated_std = float(np.std(prob_test, ddof=0)) if len(prob_test) else 0.0
    if raw_std > 1e-12:
        report["raw_to_calibrated_test_std_ratio"] = round(calibrated_std / raw_std, 6)
    if calibrator["kind"] == "platt_logistic":
        model = calibrator["model"]
        report["calibration_slope"] = round(float(model.coef_[0][0]), 8)
        report["calibration_intercept"] = round(float(model.intercept_[0]), 8)
        if abs(float(model.coef_[0][0])) < 0.10:
            report["warnings"].append("Calibration slope is near zero; raw probability differences may be flattened.")
    else:
        report["warnings"].append("Constant-prevalence calibration fallback was used; output probabilities are constant.")
    if raw_std < 0.002:
        report["warnings"].append("Raw test probabilities have very low variation; inspect the base model or baseline input.")
    if calibrated_std < 0.002:
        report["warnings"].append("Calibrated test probabilities have very low variation (possible probability collapse).")
    if len(np.unique(np.round(raw_test, 6))) <= 2:
        report["warnings"].append("Raw test probabilities have at most two distinct levels; this is expected for the BANKNIFTY binary last-return baseline.")
    return report


def walk_forward_confidence(frame: pd.DataFrame, market: str, horizon=4, folds=5,
                            min_train=300, random_state=42, prediction_records_out=None):
    if folds < 2 or horizon < 1:
        raise ValueError("folds must be >= 2 and horizon must be >= 1")
    n = len(frame)
    test_size = max(40, n // (folds + 2))
    first_test = n - folds * test_size
    if first_test - horizon < min_train:
        raise ValueError(f"Not enough rows for {folds} folds (usable={n}, min_train={min_train})")

    fold_reports = []
    pooled_y, pooled_p = [], []
    model_type = "random_forest_platt_calibrated" if market in RF_MARKETS else "last_return_baseline_logistic_calibrated"

    for fold in range(folds):
        test_start = first_test + fold * test_size
        test_end = min(test_start + test_size, n)
        test = frame.iloc[test_start:test_end]
        train_end = test_start - horizon
        outer_train = frame.iloc[:train_end]

        # Chronological inner split: early model-fit data, horizon embargo,
        # then a disjoint calibration slice. Outer test remains untouched.
        fit_end = int(len(outer_train) * 0.70)
        cal_start = fit_end + horizon
        fit = outer_train.iloc[:fit_end]
        cal = outer_train.iloc[cal_start:]
        min_fit_rows = max(150, int(min_train * 0.60))
        if len(fit) < min_fit_rows or len(cal) < 40 or len(test) < 20:
            raise ValueError(f"Fold {fold + 1} too small after calibration split: fit={len(fit)} (need {min_fit_rows}), cal={len(cal)}, test={len(test)}")
        y_fit = fit["target"].astype(int).to_numpy()
        y_cal = cal["target"].astype(int).to_numpy()
        y_test = test["target"].astype(int).to_numpy()
        if len(np.unique(y_fit)) < 2:
            raise ValueError(f"Fold {fold + 1}: fit segment has only one target class")

        if market in RF_MARKETS:
            estimator = _make_rf(random_state + fold)
            estimator.fit(fit[FEATURES], y_fit)
            raw_cal = estimator.predict_proba(cal[FEATURES])[:, 1]
            raw_test = estimator.predict_proba(test[FEATURES])[:, 1]
            calibration = _fit_probability_calibrator(raw_cal, y_cal)
            prob_test = _apply_calibrator(calibration, raw_test)
        else:
            # Baseline fallback: predict UP when the latest completed candle return > 0.
            raw_cal = (cal["return_1"].to_numpy() > 0).astype(float)
            raw_test = (test["return_1"].to_numpy() > 0).astype(float)
            calibration = _fit_probability_calibrator(raw_cal, y_cal)
            prob_test = _apply_calibrator(calibration, raw_test)

        fold_metrics = _metrics(y_test, prob_test)
        diagnostic_report = _calibration_diagnostics(
            calibration, raw_cal, y_cal, raw_test, prob_test
        )

        # Export only untouched outer-test predictions, never fit/calibration rows.
        if prediction_records_out is not None:
            for timestamp, actual, raw_probability, probability in zip(test.index, y_test, raw_test, prob_test):
                probability = float(probability)
                prediction_records_out.append({
                    "timestamp": str(timestamp),
                    "market": market,
                    "fold": int(fold + 1),
                    "actual_target": int(actual),
                    "actual_direction": "UP" if int(actual) == 1 else "DOWN",
                    "raw_probability_up": float(raw_probability),
                    "probability_up": probability,
                    "probability_down": float(1.0 - probability),
                    "predicted_direction_at_0_50": "UP" if probability >= 0.5 else "DOWN",
                    "signal": _signal(probability),
                })

        fold_reports.append({
            "fold": fold + 1,
            "fit_rows": int(len(fit)),
            "calibration_rows": int(len(cal)),
            "outer_train_rows": int(len(outer_train)),
            "test_rows": int(len(test)),
            "fit_end": str(fit.index[-1]),
            "calibration_start": str(cal.index[0]),
            "calibration_end": str(cal.index[-1]),
            "test_start": str(test.index[0]),
            "test_end": str(test.index[-1]),
            "calibration_method": calibration["kind"],
            "diagnostics": {
                "fit_target_balance": _class_balance(y_fit),
                "calibration": diagnostic_report,
                "test_target_balance": _class_balance(y_test),
            },
            "metrics": fold_metrics,
        })
        pooled_y.extend(y_test.tolist())
        pooled_p.extend(np.asarray(prob_test).tolist())

    pooled_metrics = _metrics(pooled_y, pooled_p)
    return {
        "market": market,
        "model": model_type,
        "folds": fold_reports,
        "diagnostic_policy": "Descriptive only; model, calibration method and BUY/SELL thresholds are unchanged.",
        "pooled_independent_validation": pooled_metrics,
        "signal_policy": {
            "BUY": f"calibrated P(UP) >= {BUY_THRESHOLD:.2f}",
            "SELL": f"calibrated P(UP) <= {SELL_THRESHOLD:.2f}",
            "NO TRADE": "otherwise",
            "thresholds_fixed_before_outer_test": True,
        },
        "calibration": "Platt logistic calibration trained only on a later chronological calibration slice within each outer training fold; outer test fold is independent.",
        "notes": [
            "Features use candle t or earlier; target is Close[t+horizon] > Close[t].",
            "Model-fit and calibration slices are chronological and separated by a horizon-sized embargo.",
            "No outer test labels are used for model fitting, calibration or threshold selection.",
            "BANKNIFTY intentionally uses calibrated last-return baseline fallback, not a weak ML model.",
            "Fold diagnostics report raw/calibrated probability distributions, calibration slope/intercept, class balance and collapse warnings; they do not alter model fitting or thresholds.",
            "Signal hit rate is directional correctness among BUY/SELL signals, not profitability; no costs, fills or stop-loss execution are simulated.",
        ],
    }



def _probability_fold_analysis(rows):
    """Descriptive probability diagnostics for untouched outer-test rows."""
    if not rows:
        return []
    df = pd.DataFrame(rows)
    reports = []
    for fold, group in df.groupby("fold", sort=True):
        p = group["probability_up"].astype(float)
        actual = group["actual_target"].astype(int)
        signals = group["signal"]
        traded = signals != "NO TRADE"
        buy = signals == "BUY"
        sell = signals == "SELL"
        reports.append({
            "fold": int(fold), "rows": int(len(group)),
            "actual_up_rate_pct": round(float(actual.mean() * 100), 2),
            "probability_mean_pct": round(float(p.mean() * 100), 2),
            "probability_std_pct_points": round(float(p.std(ddof=0) * 100), 2),
            "probability_min_pct": round(float(p.min() * 100), 2),
            "probability_q10_pct": round(float(p.quantile(0.10) * 100), 2),
            "probability_median_pct": round(float(p.median() * 100), 2),
            "probability_q90_pct": round(float(p.quantile(0.90) * 100), 2),
            "probability_max_pct": round(float(p.max() * 100), 2),
            "buy_count": int(buy.sum()), "sell_count": int(sell.sum()),
            "no_trade_count": int((~traded).sum()),
            "buy_hit_rate_pct": round(float((actual[buy] == 1).mean() * 100), 2) if buy.any() else None,
            "sell_hit_rate_pct": round(float((actual[sell] == 0).mean() * 100), 2) if sell.any() else None,
        })
    return reports


def _threshold_sensitivity(rows, threshold_pairs=((0.55, 0.45), (0.60, 0.40), (0.65, 0.35), (0.70, 0.30))):
    """Exploratory threshold report. Does NOT select or change production thresholds."""
    if not rows:
        return []
    df = pd.DataFrame(rows)
    reports = []
    for fold, group in df.groupby("fold", sort=True):
        p = group["probability_up"].astype(float).to_numpy()
        y = group["actual_target"].astype(int).to_numpy()
        for buy_threshold, sell_threshold in threshold_pairs:
            buy = p >= buy_threshold
            sell = p <= sell_threshold
            traded = buy | sell
            hits = (buy & (y == 1)) | (sell & (y == 0))
            reports.append({
                "fold": int(fold), "buy_threshold": buy_threshold, "sell_threshold": sell_threshold,
                "rows": int(len(group)), "buy_count": int(buy.sum()), "sell_count": int(sell.sum()),
                "no_trade_count": int((~traded).sum()),
                "coverage_pct": round(float(traded.mean() * 100), 2),
                "combined_hit_rate_pct": round(float(hits[traded].mean() * 100), 2) if traded.any() else None,
                "buy_hit_rate_pct": round(float((y[buy] == 1).mean() * 100), 2) if buy.any() else None,
                "sell_hit_rate_pct": round(float((y[sell] == 0).mean() * 100), 2) if sell.any() else None,
            })
    return reports

def run_all(period="60d", interval="15m", horizon=4, folds=5, min_rows=300, random_state=42,
            prediction_rows_by_market=None):
    results = {}
    for market, symbol in MARKETS.items():
        try:
            data = get_intraday_data(symbol, interval=interval, period=period, min_rows=min_rows)
            frame = build_frame(data, horizon=horizon)
            prediction_rows = []
            result = walk_forward_confidence(
                frame, market, horizon, folds, min_rows, random_state,
                prediction_records_out=prediction_rows,
            )
            if prediction_rows_by_market is not None:
                prediction_rows_by_market[market] = prediction_rows
            result.update({
                "symbol": normalize_symbol(symbol),
                "provider": "Yahoo Finance via yfinance",
                "interval": interval,
                "horizon_candles": int(horizon),
                "raw_candles": int(len(data)),
                "usable_rows": int(len(frame)),
                "data_start": str(data.index[0]),
                "data_end": str(data.index[-1]),
            })
            results[market] = result
        except Exception as exc:
            results[market] = {"market": market, "symbol": symbol, "error": str(exc)}
    return results


def main():
    parser = argparse.ArgumentParser(description="Calibrated confidence BUY/SELL/NO TRADE walk-forward validation")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--interval", default="15m", choices=["15m"])
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-rows", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", default="confidence_signal_validation_15m.json")
    args = parser.parse_args()
    if args.horizon < 1 or args.folds < 2:
        parser.error("--horizon must be >= 1 and --folds must be >= 2")
    prediction_rows_by_market = {}
    results = run_all(
        args.period, args.interval, args.horizon, args.folds,
        args.min_rows, args.random_state,
        prediction_rows_by_market=prediction_rows_by_market,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Add fold-level diagnostics and exploratory threshold sensitivity to JSON.
    probability_rows = []
    threshold_rows = []
    for market, rows in prediction_rows_by_market.items():
        fold_analysis = _probability_fold_analysis(rows)
        threshold_analysis = _threshold_sensitivity(rows)
        if market in results and "error" not in results[market]:
            results[market]["fold_probability_analysis"] = fold_analysis
            results[market]["threshold_sensitivity_analysis"] = threshold_analysis
        for row in fold_analysis:
            probability_rows.append({"market": market, **row})
        for row in threshold_analysis:
            threshold_rows.append({"market": market, **row})

    # Save one CSV per market plus two cross-market diagnostic reports.
    if probability_rows:
        path = out.parent / "fold_probability_analysis.csv"
        pd.DataFrame(probability_rows).to_csv(path, index=False)
        print(f"Saved fold diagnostics: {path.resolve()}")
    if threshold_rows:
        path = out.parent / "threshold_sensitivity_analysis.csv"
        pd.DataFrame(threshold_rows).to_csv(path, index=False)
        print(f"Saved threshold analysis: {path.resolve()}")

    # Save one CSV per market beside the JSON report.
    csv_names = {
        "NIFTY 50": "nifty_50_signals_15m.csv",
        "BANKNIFTY": "banknifty_signals_15m.csv",
        "SENSEX": "sensex_signals_15m.csv",
    }
    for market, filename in csv_names.items():
        rows = prediction_rows_by_market.get(market, [])
        if rows:
            csv_path = out.parent / filename
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"Saved predictions: {csv_path.resolve()}")
        elif market in results:
            print(f"No CSV predictions saved for {market}: {results[market].get('error', 'no test predictions')}")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved report: {out.resolve()}")


if __name__ == "__main__":
    main()
