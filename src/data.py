"""Market data ingestion (yfinance) with input validation and a small TTL cache."""

import re
import threading
import time

import numpy as np
import pandas as pd

TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")
VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"}

_cache: dict = {}
_lock = threading.Lock()


class DataError(Exception):
    """Raised when market data can't be fetched or the ticker is invalid."""


def clean_ticker(raw: str) -> str:
    """Normalise and validate a ticker symbol (e.g. 'reliance.ns' -> 'RELIANCE.NS')."""
    ticker = (raw or "").strip().upper()
    if not TICKER_RE.match(ticker):
        raise DataError("Invalid ticker symbol.")
    return ticker


def _cached(key, ttl, loader):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = loader()
    with _lock:
        _cache[key] = (now, value)
    return value


def clear_cache():
    with _lock:
        _cache.clear()


def _mock_prices(ticker: str, days: int = 1500) -> pd.DataFrame:
    """Deterministic synthetic OHLCV per ticker, for offline demos and tests."""
    seed = sum(ord(c) for c in ticker)
    rng = np.random.default_rng(seed)
    close = (50 + seed % 200) * np.exp(np.cumsum(rng.normal(0.0003, 0.017, days)))
    spread = np.abs(rng.normal(0, 0.008, days))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.004, days)),
        "High": close * (1 + spread),
        "Low": close * (1 - spread),
        "Close": close,
        "Volume": rng.integers(1_000_000, 9_000_000, days).astype(float),
    }, index=idx)


def get_prices(ticker: str, period: str = "2y", mock: bool = False, ttl: int = 300) -> pd.DataFrame:
    """Daily OHLCV, oldest first. Raises DataError on bad input or empty data."""
    ticker = clean_ticker(ticker)
    if period not in VALID_PERIODS:
        raise DataError(f"Period must be one of {sorted(VALID_PERIODS)}.")

    def load():
        if mock:
            days = {"1mo": 22, "3mo": 66, "6mo": 130, "1y": 260, "2y": 520}.get(period, 1500)
            return _mock_prices(ticker).tail(days)
        import yfinance as yf
        try:
            df = yf.download(ticker, period=period, interval="1d", auto_adjust=True,
                             progress=False, threads=False)
        except Exception as exc:  # network / upstream failures
            raise DataError(f"Market data unavailable for {ticker}.") from exc
        if isinstance(df.columns, pd.MultiIndex):     # newer yfinance: two header rows
            df.columns = df.columns.get_level_values(0)
        if df is None or df.empty:
            raise DataError(f"No price data found for {ticker}.")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    return _cached(("prices", ticker, period, mock), ttl, load)


def get_quote(ticker: str, mock: bool = False, ttl: int = 60) -> dict:
    """Latest close, previous close and daily change, derived from recent daily bars."""
    df = get_prices(ticker, "1mo", mock=mock, ttl=ttl)
    if len(df) < 2:
        raise DataError(f"Not enough data for {ticker}.")
    last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    return {
        "ticker": clean_ticker(ticker),
        "price": round(last, 2),
        "previous_close": round(prev, 2),
        "change": round(last - prev, 2),
        "change_pct": round((last / prev - 1) * 100, 2),
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
    }


def _parse_yf_news(n: dict) -> dict:
    """Handle both the old flat and the 2025+ nested yfinance news formats."""
    c = n.get("content", n)
    link = c.get("canonicalUrl")
    provider = c.get("provider")
    return {
        "title": c.get("title"),
        "publisher": provider.get("displayName") if isinstance(provider, dict) else c.get("publisher"),
        "url": link.get("url") if isinstance(link, dict) else c.get("link"),
        "published": c.get("pubDate") or c.get("providerPublishTime"),
    }


def get_news(ticker: str | None, api_key: str = "", mock: bool = False, limit: int = 10) -> list[dict]:
    """Headlines from NewsAPI when a key is set, otherwise from yfinance. Never raises."""
    query = clean_ticker(ticker) if ticker else "stock market"
    if mock:
        return [{"title": f"Demo mode: live {query} headlines appear here when "
                          "MARKETPULSE_MOCK is off.",
                 "publisher": "MarketPULSE", "url": "#", "published": None}]

    def load():
        items = []
        try:
            if api_key:
                import requests
                r = requests.get("https://newsapi.org/v2/everything", timeout=8, params={
                    "q": query, "language": "en", "sortBy": "publishedAt",
                    "pageSize": limit, "apiKey": api_key})
                r.raise_for_status()
                for a in r.json().get("articles", []):
                    items.append({"title": a.get("title"), "publisher": (a.get("source") or {}).get("name"),
                                  "url": a.get("url"), "published": a.get("publishedAt")})
            else:
                import yfinance as yf
                for n in (yf.Ticker(query if ticker else "^GSPC").news or [])[:limit]:
                    items.append(_parse_yf_news(n))
        except Exception:
            return []
        return [i for i in items if i.get("title")]

    return _cached(("news", query, bool(api_key)), 600, load)
