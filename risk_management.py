"""ATR risk levels and risk-based quantity calculations."""
import numpy as np
import pandas as pd
from config import ATR_PERIOD, ATR_STOP_MULTIPLIER, REWARD_RISK, RISK_PER_TRADE, MAX_CAPITAL_ALLOCATION

def calculate_atr(df, period=ATR_PERIOD):
    prev = df["Close"].shift(1)
    tr = pd.concat([(df["High"]-df["Low"]), (df["High"]-prev).abs(), (df["Low"]-prev).abs()], axis=1).max(axis=1)
    value = tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean().iloc[-1]
    if pd.isna(value) or value <= 0:
        raise ValueError("ATR could not be calculated from the supplied OHLC data.")
    return float(value)

def calculate_risk(df, entry_price, signal, atr_multiplier=ATR_STOP_MULTIPLIER, reward_risk=REWARD_RISK):
    entry = float(entry_price)
    atr = calculate_atr(df)
    distance = atr * float(atr_multiplier)
    direction = 1 if str(signal).upper() in ("BUY","STRONG BUY","HIGH PROBABILITY BUY") else -1
    if str(signal).upper() not in ("BUY","STRONG BUY","HIGH PROBABILITY BUY","SELL","STRONG SELL","HIGH PROBABILITY SELL"):
        return None, None, None
    stop = entry - direction * distance
    target = entry + direction * distance * float(reward_risk)
    return round(stop, 2), round(target, 2), round(float(reward_risk), 2)

def calculate_position_size(equity, entry_price, stop_price, risk_fraction=RISK_PER_TRADE,
                             max_allocation=MAX_CAPITAL_ALLOCATION, is_index=False):
    equity, entry_price = float(equity), float(entry_price)
    risk_per_unit = abs(float(entry_price)-float(stop_price))
    if min(equity, entry_price, risk_per_unit) <= 0:
        return 0
    risk_qty = (equity * risk_fraction) / risk_per_unit
    # Indices are represented as synthetic fractional units for research only.
    cap_qty = (equity * max_allocation) / entry_price
    qty = min(risk_qty, cap_qty)
    return float(qty) if is_index else int(qty)
