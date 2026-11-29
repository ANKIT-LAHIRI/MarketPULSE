"""Train the stacked LSTM and save it for the Flask app.

    python train.py --ticker TSLA --start 2015-01-01 --end 2026-07-01

Writes models/lstm_model.keras, models/scaler.pkl and models/lstm_model.json.
Leakage-free: chronological 70/10/20 split, scaler fitted on training rows only,
early stopping on the validation block, test block touched once at the end.
"""

import argparse
import random

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import MinMaxScaler

from src.config import Config
from src.data import clean_ticker
from src.features import FEATURES, build_table, make_windows
from src.model import build_lstm, save_artifacts


def load(ticker, start, end, mock):
    if mock:
        from src.data import _mock_prices
        return _mock_prices(ticker)
    import pandas as pd
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise SystemExit(f"No data for {ticker}.")
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker", default="TSLA")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--seq", type=int, default=Config.SEQ_LENGTH)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true", help="synthetic prices (offline smoke test)")
    a = p.parse_args()

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    random.seed(a.seed)
    np.random.seed(a.seed)
    tf.random.set_seed(a.seed)

    ticker = clean_ticker(a.ticker)
    labelled = build_table(load(ticker, a.start, a.end, a.mock)).dropna(subset=FEATURES + ["Target"])
    X, y = labelled[FEATURES].values, labelled["Target"].values.astype(int)
    n = len(labelled)
    train_end, val_end = int(n * 0.7), int(n * 0.8)

    scaler = MinMaxScaler().fit(X[:train_end])
    Xs = scaler.transform(X)
    rows = {"train": np.arange(a.seq - 1, train_end), "val": np.arange(train_end, val_end),
            "test": np.arange(val_end, n)}
    W = {k: make_windows(Xs, r, a.seq) for k, r in rows.items()}
    Y = {k: y[r] for k, r in rows.items()}

    model = build_lstm(a.seq, len(FEATURES))
    model.fit(W["train"], Y["train"], validation_data=(W["val"], Y["val"]), epochs=a.epochs,
              batch_size=a.batch_size, shuffle=False, verbose=2,
              callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                         ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)])

    pred = (model.predict(W["test"], verbose=0).flatten() > 0.5).astype(int)
    acc = accuracy_score(Y["test"], pred)
    f1 = f1_score(Y["test"], pred, average="macro", zero_division=0)
    baseline = max(Y["test"].mean(), 1 - Y["test"].mean())
    print(f"\n{ticker}: test accuracy {acc:.2%} | macro-F1 {f1:.3f} | "
          f"majority baseline {baseline:.2%} | test days {len(pred)}")

    # Frictionless backtest on the test window: long when the model says UP, cash otherwise.
    next_ret = labelled["Next_return"].values[rows["test"]]
    strategy = np.cumprod(1 + np.where(pred == 1, next_ret, 0.0)) - 1
    buy_hold = np.cumprod(1 + next_ret) - 1
    print(f"Test-window return: LSTM long-or-cash {strategy[-1]:.1%} | buy and hold {buy_hold[-1]:.1%} "
          "(no costs or slippage)")

    meta = {"ticker": ticker, "features": FEATURES, "seq_length": a.seq,
            "start": str(labelled.index[0].date()), "end": str(labelled.index[-1].date()),
            "test_start": str(labelled.index[rows["test"][0]].date()),
            "test_accuracy": round(float(acc), 4), "test_macro_f1": round(float(f1), 4),
            "majority_baseline": round(float(baseline), 4), "test_days": int(len(pred)),
            "confusion": confusion_matrix(Y["test"], pred, labels=[0, 1]).tolist(),
            "backtest": {"dates": [str(d.date()) for d in labelled.index[rows["test"]]],
                         "strategy": np.round(strategy, 5).tolist(),
                         "buy_and_hold": np.round(buy_hold, 5).tolist()}}
    save_artifacts(model, scaler, meta, Config.MODEL_PATH, Config.SCALER_PATH)
    print(f"Saved model to {Config.MODEL_PATH} and scaler to {Config.SCALER_PATH}")


if __name__ == "__main__":
    main()
