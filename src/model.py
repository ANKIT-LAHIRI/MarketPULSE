"""LSTM definition plus save/load of the model, scaler and metadata."""

import json
import pickle
from pathlib import Path


def build_lstm(seq: int, n_features: int):
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input, LSTM
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        Input(shape=(seq, n_features)),
        LSTM(64, return_sequences=True),
        BatchNormalization(),
        Dropout(0.3),
        LSTM(32),
        BatchNormalization(),
        Dropout(0.3),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def meta_path(model_path: str) -> Path:
    return Path(model_path).with_suffix(".json")


def save_artifacts(model, scaler, meta: dict, model_path: str, scaler_path: str):
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    with open(meta_path(model_path), "w") as f:
        json.dump(meta, f, indent=2)


def read_meta(model_path: str) -> dict | None:
    """Training report saved next to the model (no TensorFlow needed)."""
    path = meta_path(model_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_artifacts(model_path: str, scaler_path: str):
    """Returns (model, scaler, meta) or raises FileNotFoundError / ImportError."""
    if not (Path(model_path).exists() and Path(scaler_path).exists()):
        raise FileNotFoundError("Trained model not found. Run: python train.py")
    from tensorflow.keras.models import load_model

    model = load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    meta = {}
    if meta_path(model_path).exists():
        meta = json.loads(meta_path(model_path).read_text())
    return model, scaler, meta
