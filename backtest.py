"""Daily OHLC backtest with next-open entries, conservative fills and costs."""
import numpy as np
import pandas as pd
from config import (INITIAL_CAPITAL, RISK_PER_TRADE, MAX_CAPITAL_ALLOCATION,
                    ATR_STOP_MULTIPLIER, REWARD_RISK, MAX_HOLDING_DAYS,
                    TRANSACTION_COST_PER_SIDE, SLIPPAGE_PER_SIDE)
from technical import add_indicators, get_signal_from_row
from risk_management import calculate_position_size

def backtest_strategy(symbol, initial_capital=INITIAL_CAPITAL, risk_per_trade=RISK_PER_TRADE,
                      max_holding_days=MAX_HOLDING_DAYS, data=None):
    """Signal at day close; enter next open. Index sizing is synthetic cash-equivalent units."""
    try:
        if data is None:
            from data_fetcher import get_stock_data
            data = get_stock_data(symbol, period="10y", min_rows=260)
        df = add_indicators(data).dropna().copy()
        if len(df) < 220:
            raise ValueError("Not enough history after indicator warm-up (need about 220+ rows).")

        capital = float(initial_capital)
        peak = capital
        max_dd = 0.0
        trades, equity_curve = [], [round(capital, 2)]
        gross_profit = gross_loss = 0.0
        wins = losses = 0
        i = 0
        is_index = str(symbol).startswith("^")

        while i < len(df) - 1:
            row = df.iloc[i]
            signal = get_signal_from_row(row)
            if signal == "HOLD":
                i += 1
                continue

            entry_i = i + 1
            raw_entry = float(df["Open"].iloc[entry_i])
            atr = float(row["ATR"])  # known at prior close
            if not np.isfinite(raw_entry) or not np.isfinite(atr) or raw_entry <= 0 or atr <= 0:
                i += 1
                continue

            direction = 1 if signal == "BUY" else -1
            risk_distance = atr * ATR_STOP_MULTIPLIER
            initial_stop = raw_entry - direction * risk_distance
            target = raw_entry + direction * risk_distance * REWARD_RISK
            qty = calculate_position_size(capital, raw_entry, initial_stop, risk_per_trade,
                                          MAX_CAPITAL_ALLOCATION, is_index=is_index)
            if qty <= 0:
                i += 1
                continue

            last_i = min(entry_i + max_holding_days - 1, len(df) - 1)
            exit_price, exit_reason, exit_i = None, "TIME_EXIT", last_i
            active_stop = initial_stop

            for j in range(entry_i, last_i + 1):
                op = float(df["Open"].iloc[j])
                hi = float(df["High"].iloc[j])
                lo = float(df["Low"].iloc[j])

                # Opening gaps: fill at open if worse than stop. Profit target is capped at target.
                if direction == 1:
                    if op <= active_stop:
                        exit_price, exit_reason, exit_i = op, "GAP_STOP", j
                        break
                    if op >= target:
                        exit_price, exit_reason, exit_i = target, "TARGET_GAP", j
                        break
                    stop_hit, target_hit = lo <= active_stop, hi >= target
                else:
                    if op >= active_stop:
                        exit_price, exit_reason, exit_i = op, "GAP_STOP", j
                        break
                    if op <= target:
                        exit_price, exit_reason, exit_i = target, "TARGET_GAP", j
                        break
                    stop_hit, target_hit = hi >= active_stop, lo <= target

                # Daily OHLC cannot reveal which level came first: assume stop first.
                if stop_hit:
                    exit_price, exit_reason, exit_i = active_stop, "STOP_LOSS", j
                    break
                if target_hit:
                    exit_price, exit_reason, exit_i = target, "TARGET", j
                    break

                # Update trailing stop only after today's range is processed; applies tomorrow.
                bar_atr = float(df["ATR"].iloc[j])
                if direction == 1:
                    if hi >= raw_entry + risk_distance:
                        active_stop = max(active_stop, raw_entry)
                    active_stop = max(active_stop, hi - bar_atr * 1.5)
                else:
                    if lo <= raw_entry - risk_distance:
                        active_stop = min(active_stop, raw_entry)
                    active_stop = min(active_stop, lo + bar_atr * 1.5)

            if exit_price is None:
                exit_price = float(df["Close"].iloc[exit_i])

            entry_fill = raw_entry * (1 + SLIPPAGE_PER_SIDE * direction)
            exit_fill = exit_price * (1 - SLIPPAGE_PER_SIDE * direction)
            gross = (exit_fill - entry_fill) * qty * direction
            costs = (abs(entry_fill * qty) + abs(exit_fill * qty)) * TRANSACTION_COST_PER_SIDE
            net = gross - costs
            capital += net
            if net > 0:
                wins += 1
                gross_profit += net
            else:
                losses += 1
                gross_loss += abs(net)
            peak = max(peak, capital)
            max_dd = min(max_dd, capital - peak)

            trades.append({
                "signal": signal, "signal_date": str(df.index[i].date()),
                "entry_date": str(df.index[entry_i].date()),
                "exit_date": str(df.index[exit_i].date()),
                "entry": round(raw_entry, 2), "exit": round(float(exit_price), 2),
                "initial_stop": round(float(initial_stop), 2),
                "final_stop": round(float(active_stop), 2),
                "target": round(float(target), 2), "quantity": round(float(qty), 4),
                "gross_profit": round(float(gross), 2), "costs": round(float(costs), 2),
                "profit": round(float(net), 2), "exit_reason": exit_reason,
                "holding_days": int(exit_i - entry_i + 1),
                "rsi_at_signal": round(float(row["RSI"]), 2),
                "adx_at_signal": round(float(row["ADX"]), 2)
            })
            equity_curve.append(round(capital, 2))
            i = exit_i + 1  # no overlapping positions

        count = len(trades)
        total = capital - float(initial_capital)
        win_rate = wins / count * 100 if count else 0.0
        pf = gross_profit / gross_loss if gross_loss > 0 else (999.99 if gross_profit > 0 else 0.0)
        trade_returns = np.array([t["profit"] / initial_capital for t in trades], dtype=float)
        sharpe = float(np.mean(trade_returns) / np.std(trade_returns) * np.sqrt(len(trade_returns))) if len(trade_returns) > 1 and np.std(trade_returns) > 0 else 0.0

        return {
            "symbol": symbol, "total_trades": count, "winning_trades": wins,
            "losing_trades": losses, "win_rate": round(win_rate, 2),
            "initial_capital": round(float(initial_capital), 2),
            "final_capital": round(capital, 2), "total_profit": round(total, 2),
            "total_return": round(total / initial_capital * 100, 2),
            "gross_profit": round(gross_profit, 2), "gross_loss": round(gross_loss, 2),
            "profit_factor": round(pf, 2), "max_drawdown": round(max_dd, 2),
            "sharpe_ratio": round(sharpe, 2), "equity_curve": equity_curve,
            "trades": trades,
            "backtest_note": "Research simulation only. Win rate is historical hit rate, not prediction accuracy. Index quantity is synthetic, not exchange lot sizing."
        }
    except Exception as exc:
        return {"symbol": symbol, "error": str(exc), "total_trades": 0,
                "winning_trades": 0, "losing_trades": 0, "win_rate": 0,
                "total_profit": 0, "total_return": 0, "profit_factor": 0,
                "max_drawdown": 0, "sharpe_ratio": 0, "trades": []}

def backtest_all_indices(initial_capital=INITIAL_CAPITAL):
    from data_fetcher import get_stock_data
    results = {}
    for label, symbol in (("NIFTY 50", "^NSEI"), ("BANKNIFTY", "^NSEBANK"), ("SENSEX", "^BSESN")):
        try:
            data = get_stock_data(symbol, period="10y", min_rows=260)
            results[label] = backtest_strategy(symbol, initial_capital=initial_capital, data=data)
        except Exception as exc:
            results[label] = {"symbol": symbol, "error": str(exc)}
    return results
