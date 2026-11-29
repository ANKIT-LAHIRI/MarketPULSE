"""Application settings, read from environment variables (and .env if present)."""

import os
import secrets
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def database_url() -> str:
    """MySQL when MYSQL_HOST is set, otherwise a local SQLite file (zero setup)."""
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    host = os.getenv("MYSQL_HOST")
    if host:
        user = os.getenv("MYSQL_USER", "marketpulse")
        pwd = os.getenv("MYSQL_PASSWORD", "")
        port = os.getenv("MYSQL_PORT", "3306")
        db = os.getenv("MYSQL_DATABASE", "marketpulse")
        return f"mysql+mysqlconnector://{user}:{pwd}@{host}:{port}/{db}"
    return f"sqlite:///{BASE_DIR / 'marketpulse.db'}"


class Config:
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    DATABASE_URL = database_url()

    MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "lstm_model.keras"))
    SCALER_PATH = os.getenv("SCALER_PATH", str(BASE_DIR / "models" / "scaler.pkl"))
    SEQ_LENGTH = int(os.getenv("SEQ_LENGTH", 60))

    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
    MOCK_DATA = _bool("MARKETPULSE_MOCK")          # synthetic prices: offline demo and tests
    CACHE_TTL = int(os.getenv("CACHE_TTL", 300))   # seconds to cache market data

    BUY_THRESHOLD = float(os.getenv("BUY_THRESHOLD", 0.55))
    SELL_THRESHOLD = float(os.getenv("SELL_THRESHOLD", 0.45))
    RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", 60))
    PREDICTION_LOG_INTERVAL = int(os.getenv("PREDICTION_LOG_INTERVAL", 900))  # store at most one per ticker per 15 min

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE")  # set true behind HTTPS
    TESTING = False
