"""Market data download and normalization for daily and intraday research.

Yahoo Finance intraday history is provider-limited. For 15-minute candles, this
module requests at most 60 calendar days per download and fails clearly when
the provider returns insufficient data. Do not treat this feed as exchange-
licensed real-time data.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from config import INDEX_SYMBOLS, MIN_HISTORY_ROWS

INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
INTRADAY_MAX_DAYS = 60


def normalize_symbol(symbol: str) -> str:
    raw = str(symbol or "").strip().upper()
    return INDEX_SYMBOLS.get(raw, raw)


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("Yahoo Finance returned no market data.")
    data = df.copy()

    # yfinance may return (Price, Ticker) or (Ticker, Price) columns.
    if isinstance(data.columns, pd.MultiIndex):
        level0 = [str(x).strip().title() for x in data.columns.get_level_values(0)]
        level1 = [str(x).strip().title() for x in data.columns.get_level_values(1)]
        required = {"Open", "High", "Low", "Close"}
        if required.issubset(set(level0)):
            data.columns = data.columns.get_level_values(0)
        elif required.issubset(set(level1)):
            data.columns = data.columns.get_level_values(1)
        else:
            data.columns = data.columns.get_level_values(0)

    data.columns = [str(c).strip().title() for c in data.columns]
    # Keep the first occurrence after flattening MultiIndex columns.
    data = data.loc[:, ~pd.Index(data.columns).duplicated(keep="first")]

    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    if "Volume" not in data.columns:
        data["Volume"] = 0.0

    for col in required + ["Volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data.dropna(subset=required)
    data = data[(data["High"] >= data["Low"]) &
                (data["High"] >= data[["Open", "Close"]].max(axis=1)) &
                (data["Low"] <= data[["Open", "Close"]].min(axis=1)) &
                (data["High"] > 0) & (data["Low"] > 0)]
    return data


def get_stock_data(symbol, period="10y", interval="1d", min_rows=MIN_HISTORY_ROWS):
    """Daily or other provider-supported OHLCV download (legacy-compatible)."""
    symbol = normalize_symbol(symbol)
    raw = yf.download(
        symbol, period=period, interval=interval, auto_adjust=True,
        progress=False, threads=False, group_by="column"
    )
    data = clean_ohlcv(raw)
    if len(data) < min_rows:
        raise ValueError(
            f"Only {len(data)} {interval} rows available; need at least {min_rows}."
        )
    return data


def get_intraday_data(symbol, interval="15m", period="60d", min_rows=300):
    """Download intraday candles, enforcing Yahoo's short-history constraint.

    The requested period is capped at 60 calendar days for intraday intervals.
    This function returns provider timestamps as-is (normally exchange-local
    timezone-aware timestamps); callers must not silently relabel timezones.
    """
    if interval not in INTRADAY_INTERVALS:
        raise ValueError(
            f"Unsupported intraday interval {interval!r}. "
            f"Choose one of: {', '.join(sorted(INTRADAY_INTERVALS))}."
        )
    # yfinance/Yahoo generally limits intraday history to roughly 60 days.
    period_days = int(str(period).lower().removesuffix("d")) if str(period).lower().endswith("d") else 60
    period_days = max(1, min(period_days, INTRADAY_MAX_DAYS))
    safe_period = f"{period_days}d"

    ticker = normalize_symbol(symbol)
    raw = yf.download(
        ticker, period=safe_period, interval=interval, auto_adjust=True,
        progress=False, threads=False, group_by="column"
    )
    data = clean_ohlcv(raw)
    if len(data) < min_rows:
        raise ValueError(
            f"Only {len(data)} {interval} candles returned for {ticker}; "
            f"need at least {min_rows}. Provider history/market holidays may limit data."
        )
    return data


def get_latest_price(symbol):
    data = get_stock_data(symbol, period="5d", min_rows=1)
    return float(data["Close"].iloc[-1])
