"""Inference and Buy / Sell / Hold mapping.

Uses the trained LSTM from train.py when it exists. If TensorFlow or the saved
model is missing, it falls back to a per-ticker logistic regression trained
chronologically on that ticker's own history, so the app still works, and the
response says which model produced the number.
"""

import logging
import threading

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

from .data import get_prices
from .features import FEATURES, build_table

log = logging.getLogger(__name__)


def to_signal(prob_up: float, buy: float = 0.55, sell: float = 0.45) -> str:
    if prob_up >= buy:
        return "BUY"
    if prob_up <= sell:
        return "SELL"
    return "HOLD"


class Predictor:
    def __init__(self, model_path: str, scaler_path: str, seq_length: int = 60,
                 buy: float = 0.55, sell: float = 0.45, mock: bool = False, ttl: int = 300):
        self.model_path, self.scaler_path = model_path, scaler_path
        self.seq, self.buy, self.sell, self.mock, self.ttl = seq_length, buy, sell, mock, ttl
        self._lstm = None
        self._loaded = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------ loading
    def _load_lstm(self):
        with self._lock:
            if self._loaded:
                return self._lstm
            self._loaded = True
            try:
                from .model import load_artifacts
                model, scaler, meta = load_artifacts(self.model_path, self.scaler_path)
                self.seq = int(meta.get("seq_length", self.seq))
                self._lstm = (model, scaler, meta)
                log.info("Loaded LSTM from %s", self.model_path)
            except (FileNotFoundError, ImportError) as exc:
                log.warning("LSTM unavailable (%s); using logistic-regression fallback.", exc)
                self._lstm = None
            return self._lstm

    @property
    def model_name(self) -> str:
        return "Stacked LSTM" if self._load_lstm() else "Logistic regression (fallback)"

    # ---------------------------------------------------------- inference
    def _lstm_probability(self, clean):
        model, scaler, _ = self._lstm
        x = scaler.transform(clean[FEATURES].values)
        if len(x) < self.seq:
            raise ValueError(f"Need at least {self.seq} days of history.")
        window = x[-self.seq:].reshape(1, self.seq, len(FEATURES))
        return float(model.predict(window, verbose=0)[0, 0])

    @staticmethod
    def _fallback_probability(clean):
        labelled = clean.dropna(subset=["Target"])
        if len(labelled) < 120:
            raise ValueError("Not enough history to make a prediction.")
        cut = int(len(labelled) * 0.8)                   # chronological; scaler fit on train only
        scaler = MinMaxScaler().fit(labelled[FEATURES].values[:cut])
        clf = LogisticRegression(max_iter=1000)
        clf.fit(scaler.transform(labelled[FEATURES].values[:cut]), labelled["Target"].values[:cut].astype(int))
        holdout = clf.score(scaler.transform(labelled[FEATURES].values[cut:]),
                            labelled["Target"].values[cut:].astype(int))
        latest = scaler.transform(clean[FEATURES].values[-1:])
        return float(clf.predict_proba(latest)[0, 1]), float(holdout)

    def predict(self, ticker: str) -> dict:
        prices = get_prices(ticker, "5y", mock=self.mock, ttl=self.ttl)
        table = build_table(prices)
        clean = table.dropna(subset=FEATURES)
        lstm = self._load_lstm()
        holdout = None
        if lstm:
            prob = self._lstm_probability(clean)
            name = "Stacked LSTM"
        else:
            prob, holdout = self._fallback_probability(clean)
            name = "Logistic regression (fallback)"

        last_close = float(prices["Close"].iloc[-1])
        direction = "UP" if prob >= 0.5 else "DOWN"
        result = {
            "ticker": ticker,
            "as_of": prices.index[-1].strftime("%Y-%m-%d"),
            "last_close": round(last_close, 2),
            "probability_up": round(prob, 4),
            "direction": direction,
            "recommendation": to_signal(prob, self.buy, self.sell),
            "confidence": round(abs(prob - 0.5) * 2, 4),   # 0 = coin flip, 1 = certain
            "model": name,
            "disclaimer": "Statistical estimate, barely above chance. Not investment advice.",
        }
        if holdout is not None:
            result["holdout_accuracy"] = round(holdout, 4)
        return result

