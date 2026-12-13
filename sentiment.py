"""Optional headline sentiment; neutral when TextBlob or headlines are unavailable."""
def get_sentiment(headlines):
    if not headlines:
        return "Neutral"
    try:
        from textblob import TextBlob
        scores = [TextBlob(str(h)).sentiment.polarity for h in headlines if h]
        if not scores: return "Neutral"
        avg = sum(scores) / len(scores)
        if avg > 0.10: return "Positive"
        if avg < -0.10: return "Negative"
    except Exception:
        pass
    return "Neutral"
