"""Feature engineering shared by training and inference (one source of truth)."""

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD

# Six stationary features; identical to notebooks/marketpulse_research.py
FEATURES = ["Return", "Volume_chg", "HL_range", "RSI", "MACD_diff", "Stoch"]


def build_table(prices: pd.DataFrame) -> pd.DataFrame:
    """Features for every day plus the next-day target (NaN on the latest day)."""
    close = prices["Close"]
    t = pd.DataFrame(index=prices.index)
    t["Close"] = close
    t["Return"] = close.pct_change()
    t["Volume_chg"] = np.log1p(prices["Volume"]).diff()
    t["HL_range"] = (prices["High"] - prices["Low"]) / close
    t["RSI"] = RSIIndicator(close, window=14).rsi()
    t["MACD_diff"] = MACD(close).macd_diff() / close
    t["Stoch"] = StochasticOscillator(prices["High"], prices["Low"], close).stoch()
    t["Next_return"] = close.pct_change().shift(-1)
    t["Target"] = (t["Next_return"] > 0).astype(float)
    t.loc[t["Next_return"].isna(), "Target"] = np.nan
    return t.replace([np.inf, -np.inf], np.nan)


def indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Chart-friendly indicators: close, SMA20/50, RSI, MACD line/signal."""
    close = prices["Close"]
    macd = MACD(close)
    return pd.DataFrame({
        "close": close,
        "sma20": close.rolling(20).mean(),
        "sma50": close.rolling(50).mean(),
        "rsi": RSIIndicator(close, window=14).rsi(),
        "macd": macd.macd(),
        "macd_signal": macd.macd_signal(),
        "volume": prices["Volume"],
    }, index=prices.index)


def make_windows(x: np.ndarray, rows: np.ndarray, seq: int) -> np.ndarray:
    """One window per row t, covering rows [t-seq+1 .. t] (past data only)."""
    return np.stack([x[t - seq + 1: t + 1] for t in rows])
