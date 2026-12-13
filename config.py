"""Central configuration for daily swing trading."""
INITIAL_CAPITAL = 100_000.0
RISK_PER_TRADE = 0.005          # 0.5% of current equity
MAX_CAPITAL_ALLOCATION = 0.95   # maximum notional exposure
ATR_PERIOD = 14
ATR_STOP_MULTIPLIER = 2.0
REWARD_RISK = 2.0
MAX_HOLDING_DAYS = 15
ADX_TREND_THRESHOLD = 20.0
TRANSACTION_COST_PER_SIDE = 0.0005  # 5 bps per side; adjust to broker/instrument
SLIPPAGE_PER_SIDE = 0.0002          # 2 bps per side
MIN_HISTORY_ROWS = 260
LOOKBACK_DAYS = 60
INDEX_SYMBOLS = {
    "NIFTY": "^NSEI",
    "NIFTY 50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}
DEFAULT_SYMBOL = "^NSEBANK"
