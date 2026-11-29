"""Alert rule engine: price breakouts, trend reversals, high volatility."""

import numpy as np
import pandas as pd
from ta.trend import MACD


def evaluate(ticker: str, prices: pd.DataFrame, lookback: int = 20) -> list[dict]:
    """Return the alerts that fire on the most recent trading day."""
    alerts = []
    if len(prices) < max(lookback + 2, 60):
        return alerts
    close, high, low = prices["Close"], prices["High"], prices["Low"]
    today = float(close.iloc[-1])

    prior_high = float(high.iloc[-lookback - 1:-1].max())
    prior_low = float(low.iloc[-lookback - 1:-1].min())
    if today > prior_high:
        alerts.append(_alert(ticker, "breakout_up", "info",
                             f"{ticker} closed at {today:.2f}, above its {lookback}-day high of {prior_high:.2f}."))
    elif today < prior_low:
        alerts.append(_alert(ticker, "breakout_down", "warning",
                             f"{ticker} closed at {today:.2f}, below its {lookback}-day low of {prior_low:.2f}."))

    diff = MACD(close).macd_diff()
    if len(diff.dropna()) >= 2:
        prev, curr = float(diff.iloc[-2]), float(diff.iloc[-1])
        if prev <= 0 < curr:
            alerts.append(_alert(ticker, "trend_reversal_up", "info",
                                 f"{ticker}: MACD crossed above its signal line (possible bullish reversal)."))
        elif prev >= 0 > curr:
            alerts.append(_alert(ticker, "trend_reversal_down", "warning",
                                 f"{ticker}: MACD crossed below its signal line (possible bearish reversal)."))

    returns = close.pct_change().dropna()
    short_vol = float(returns.tail(lookback).std() * np.sqrt(252))
    long_vol = float(returns.tail(120).std() * np.sqrt(252))
    if long_vol > 0 and short_vol > 1.5 * long_vol:
        alerts.append(_alert(ticker, "high_volatility", "warning",
                             f"{ticker}: {lookback}-day volatility {short_vol:.0%} is over 1.5x "
                             f"its 6-month level ({long_vol:.0%})."))
    return alerts


def _alert(ticker, kind, severity, message):
    return {"ticker": ticker, "type": kind, "severity": severity, "message": message}
