"""
One-step-ahead daily LSTM forecaster.
Scaler and model are stored together per ticker so inference uses the exact training transform.
TensorFlow is optional; a transparent EMA/ATR baseline is returned if it is not installed.
"""
import os, re, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from data_fetcher import get_stock_data
from technical import add_indicators
from config import LOOKBACK_DAYS

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

def _safe_name(symbol):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(symbol))

def _features(df):
    x = add_indicators(df)
    cols = ["Close", "Volume", "RSI", "MACD", "ATR"]
    x[cols] = x[cols].replace([np.inf, -np.inf], np.nan)
    return x[cols].dropna(), cols

def _baseline_prediction(df):
    close = df["Close"].astype(float)
    ema = close.ewm(span=10, adjust=False).mean().iloc[-1]
    momentum = close.pct_change(5).iloc[-1]
    momentum = 0.0 if pd.isna(momentum) else float(np.clip(momentum, -0.02, 0.02))
    return float(ema * (1 + momentum * 0.20))

def train_and_predict(stock_symbol, force_retrain=False):
    df = get_stock_data(stock_symbol, period="10y", min_rows=260)
    features, cols = _features(df)
    if len(features) < LOOKBACK_DAYS + 100:
        return _baseline_prediction(df)
    model_file = os.path.join(MODEL_DIR, _safe_name(stock_symbol) + "_lstm.keras")
    bundle_file = os.path.join(MODEL_DIR, _safe_name(stock_symbol) + "_scalers.joblib")
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential, load_model
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except Exception:
        warnings.warn("TensorFlow unavailable; using EMA/momentum baseline prediction.")
        return _baseline_prediction(df)

    # Refit the scaler and model together on every request to avoid stale transforms.
    # A later production deployment can cache this bundle with a training-date check.
    values = features[cols].values.astype("float32")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    X, y = [], []
    for i in range(LOOKBACK_DAYS, len(scaled)):
        X.append(scaled[i-LOOKBACK_DAYS:i])
        y.append(scaled[i, 0])
    X, y = np.asarray(X), np.asarray(y)
    split = max(int(len(X)*0.85), 1)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = (X[split:], y[split:]) if split < len(X) else (None, None)
    model = Sequential([
        LSTM(48, return_sequences=True, input_shape=(LOOKBACK_DAYS, len(cols))),
        Dropout(0.15), LSTM(24), Dense(16, activation="relu"), Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)] if X_val is not None else []
    fit_args = {"epochs": 30, "batch_size": 32, "verbose": 0, "shuffle": False}
    if X_val is not None:
        fit_args["validation_data"] = (X_val, y_val)
    if callbacks:
        fit_args["callbacks"] = callbacks
    model.fit(X_train, y_train, **fit_args)

    last_window = scaled[-LOOKBACK_DAYS:].reshape(1, LOOKBACK_DAYS, len(cols))
    pred_scaled = float(model.predict(last_window, verbose=0)[0][0])
    # Inverse only the Close dimension using a separate scaler fitted on Close.
    close_scaler = MinMaxScaler().fit(features[["Close"]].values)
    predicted = float(close_scaler.inverse_transform(np.array([[pred_scaled]]))[0][0])
    model.save(model_file)
    joblib.dump({"feature_scaler": scaler, "close_scaler": close_scaler,
                 "feature_columns": cols, "lookback": LOOKBACK_DAYS,
                 "trained_through": str(features.index[-1])}, bundle_file)
    return round(predicted, 2)
