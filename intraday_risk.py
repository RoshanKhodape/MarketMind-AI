"""Research-only ATR levels and cost-aware synthetic index position sizing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from intraday_config import (
    ATR_PERIOD, ATR_STOP_MULTIPLIER, REWARD_RISK, INITIAL_CAPITAL,
    RISK_PER_TRADE, MAX_CAPITAL_ALLOCATION,
    TRANSACTION_COST_PER_SIDE, SLIPPAGE_PER_SIDE,
)


def calculate_atr(data: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    close = pd.to_numeric(data["Close"], errors="coerce")
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().iloc[-1]
    if pd.isna(atr) or float(atr) <= 0:
        raise ValueError("15m ATR unavailable; cannot calculate risk levels.")
    return float(atr)


def build_risk_levels(data: pd.DataFrame, entry: float, signal: str) -> dict:
    signal = str(signal).upper()
    if signal not in {"BUY", "SELL"}:
        return {"stop_loss": None, "target": None, "risk_reward": REWARD_RISK,
                "quantity_estimate": 0, "risk_budget": 0, "estimated_round_trip_cost_pct": None}
    entry = float(entry)
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError("Invalid entry price for risk calculation.")
    atr = calculate_atr(data)
    direction = 1 if signal == "BUY" else -1
    distance = atr * ATR_STOP_MULTIPLIER
    stop = entry - direction * distance
    target = entry + direction * distance * REWARD_RISK

    risk_budget = INITIAL_CAPITAL * RISK_PER_TRADE
    round_trip_cost_fraction = 2 * (TRANSACTION_COST_PER_SIDE + SLIPPAGE_PER_SIDE)
    effective_risk_per_unit = distance + entry * round_trip_cost_fraction
    risk_qty = risk_budget / effective_risk_per_unit
    cap_qty = (INITIAL_CAPITAL * MAX_CAPITAL_ALLOCATION) / entry
    quantity = max(0.0, min(risk_qty, cap_qty))
    return {
        "atr": round(atr, 2),
        "stop_loss": round(stop, 2),
        "target": round(target, 2),
        "risk_reward": REWARD_RISK,
        "risk_budget": round(risk_budget, 2),
        "quantity_estimate": round(quantity, 4),
        "estimated_round_trip_cost_pct": round(round_trip_cost_fraction * 100, 4),
        "quantity_note": "Synthetic index units for research only; not an exchange lot-size or executable quantity.",
    }
