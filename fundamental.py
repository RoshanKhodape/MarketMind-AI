"""Optional company fundamentals. Yahoo Finance indices generally have no fundamentals."""
import yfinance as yf
def get_fundamentals(symbol):
    if str(symbol).startswith("^"):
        return {"pe": None, "eps": None, "market_cap": None, "available": False}
    try:
        info = yf.Ticker(symbol).info or {}
        return {"pe": info.get("trailingPE") or info.get("forwardPE"),
                "eps": info.get("trailingEps"), "market_cap": info.get("marketCap"),
                "available": True}
    except Exception:
        return {"pe": None, "eps": None, "market_cap": None, "available": False}
