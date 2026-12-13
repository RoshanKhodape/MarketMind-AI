"""Prediction-to-signal conversion with a volatility-aware dead band."""
def get_ai_signal(current_price, predicted_price, atr=None, min_move_pct=0.003):
    current_price, predicted_price = float(current_price), float(predicted_price)
    if current_price <= 0:
        return "HOLD"
    threshold = max(current_price * min_move_pct, float(atr or 0) * 0.15)
    difference = predicted_price - current_price
    if difference > threshold:
        return "BUY"
    if difference < -threshold:
        return "SELL"
    return "HOLD"
