"""Consensus signal. Fundamentals/sentiment are optional and never required for indices."""
def generate_final_signal(tech_signal, ai_signal, sentiment_signal="Neutral", fundamental_data=None):
    tech = str(tech_signal or "HOLD").upper()
    ai = str(ai_signal or "HOLD").upper()
    sent = str(sentiment_signal or "NEUTRAL").capitalize()
    score = 0
    score += 2 if tech in ("STRONG BUY","BUY") else (-2 if tech in ("STRONG SELL","SELL") else 0)
    score += 1 if ai == "BUY" else (-1 if ai == "SELL" else 0)
    # Weak/optional external data can only break a tie, not create a trade alone.
    if sent == "Positive": score += 0.5
    elif sent == "Negative": score -= 0.5
    if isinstance(fundamental_data, dict):
        eps, pe = fundamental_data.get("eps"), fundamental_data.get("pe")
        try:
            if eps is not None and float(eps) > 0 and pe is not None and 0 < float(pe) < 40 and score > 0:
                score += 0.25
        except (TypeError, ValueError):
            pass
    if score >= 2.5: return "BUY"
    if score <= -2.5: return "SELL"
    return "WAIT / HOLD"
