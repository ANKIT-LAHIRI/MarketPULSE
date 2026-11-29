"""End-to-end tests on synthetic prices (no internet, no TensorFlow needed).

    pytest -q
"""

import os
import re

import pytest

os.environ["MARKETPULSE_MOCK"] = "1"
os.environ["DATABASE_URL"] = "sqlite://"

from app import create_app  # noqa: E402
from src import alerts  # noqa: E402
from src.data import DataError, _mock_prices, clean_ticker  # noqa: E402
from src.features import FEATURES, build_table  # noqa: E402
from src.predict import to_signal  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    app = create_app({
        "DATABASE_URL": f"sqlite:///{tmp_path / 'test.db'}",
        "MOCK_DATA": True,
        "MODEL_PATH": str(tmp_path / "none.keras"),     # force the fallback model
        "SCALER_PATH": str(tmp_path / "none.pkl"),
        "RATE_LIMIT_PER_MIN": 1000,
        "SECRET_KEY": "test",
    })
    return app.test_client()


def csrf(client):
    html = client.get("/").get_data(as_text=True)
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def register(client, username="ankit", password="password123"):
    token = csrf(client)
    r = client.post("/register", data={"username": username, "password": password,
                                       "csrf_token": token})
    return r, csrf(client)          # the token rotates on login


# ------------------------------------------------------------------ units
def test_clean_ticker():
    assert clean_ticker(" reliance.ns ") == "RELIANCE.NS"
    for bad in ["", "AAPL; DROP TABLE", "<script>", "A" * 20]:
        with pytest.raises(DataError):
            clean_ticker(bad)


def test_features_have_no_lookahead():
    prices = _mock_prices("MSFT")
    table = build_table(prices)
    truncated = build_table(prices.iloc[:-50])
    common = truncated.dropna(subset=FEATURES).index[-1]
    # features for a past day must not change when future rows are added
    assert (table.loc[common, FEATURES] - truncated.loc[common, FEATURES]).abs().max() < 1e-9
    assert pd_isna(table["Target"].iloc[-1])


def pd_isna(v):
    return v != v


def test_signal_mapping():
    assert to_signal(0.7) == "BUY"
    assert to_signal(0.3) == "SELL"
    assert to_signal(0.5) == "HOLD"


def test_alerts_return_well_formed_items():
    out = alerts.evaluate("TSLA", _mock_prices("TSLA"))
    for a in out:
        assert set(a) == {"ticker", "type", "severity", "message"}


# ------------------------------------------------------------------- API
def test_pages_and_headers(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in r.headers
    assert client.get("/login").status_code == 200
    assert client.get("/dashboard").status_code == 302   # login required


def test_health(client):
    body = client.get("/healthz").get_json()
    assert body["status"] == "ok" and body["mock_data"] is True


def test_quote_predict_history(client):
    q = client.get("/api/quote/aapl").get_json()
    assert q["ticker"] == "AAPL" and q["price"] > 0

    p = client.get("/api/predict/AAPL").get_json()
    assert 0 <= p["probability_up"] <= 1
    assert p["recommendation"] in {"BUY", "SELL", "HOLD"}
    assert p["model"].startswith("Logistic")

    h = client.get("/api/history/AAPL?period=3mo").get_json()
    assert len(h["dates"]) == len(h["close"]) == 66

    client.get("/api/predict/AAPL")                    # repeat within 15 min is not stored again
    hist = client.get("/api/predictions/AAPL").get_json()
    assert len(hist) == 1 and hist[0]["ticker"] == "AAPL"


def test_invalid_ticker_is_400(client):
    r = client.get("/api/predict/bad%20ticker!")
    assert r.status_code == 400 and "error" in r.get_json()


def test_news(client):
    assert client.get("/api/news?ticker=MSFT").get_json()[0]["title"]


def test_auth_and_watchlist_flow(client):
    r, token = register(client)
    assert r.status_code == 302 and r.headers["Location"].endswith("/dashboard")
    assert client.get("/dashboard").status_code == 200

    h = {"X-CSRF-Token": token}
    assert client.post("/api/favourites", json={"ticker": "msft"}, headers=h).status_code == 201
    assert client.post("/api/favourites", json={"ticker": "MSFT"}, headers=h).status_code == 200  # duplicate
    rows = client.get("/api/favourites").get_json()
    assert [r["ticker"] for r in rows] == ["MSFT"] and "recommendation" in rows[0]
    assert isinstance(client.get("/api/alerts").get_json(), list)
    assert client.delete("/api/favourites/MSFT", headers=h).status_code == 200
    assert client.get("/api/favourites").get_json() == []


def test_csrf_required(client):
    _, token = register(client)
    r = client.post("/api/favourites", json={"ticker": "MSFT"})   # no token
    assert r.status_code == 400


def test_duplicate_username_and_bad_login(client):
    register(client)
    client.post("/logout", data={"csrf_token": csrf(client)})
    r, _ = register(client)
    assert b"already registered" in r.data
    token = csrf(client)
    r = client.post("/login", data={"username": "ankit", "password": "wrong-pass", "csrf_token": token})
    assert b"Wrong username or password" in r.data
    r = client.post("/login", data={"username": "ankit", "password": "password123", "csrf_token": token})
    assert r.status_code == 302


def test_open_redirect_blocked(client):
    register(client)
    client.post("/logout", data={"csrf_token": csrf(client)})
    token = csrf(client)
    r = client.post("/login?next=//evil.com", data={"username": "ankit", "password": "password123",
                                                    "csrf_token": token})
    assert r.headers["Location"].endswith("/dashboard")


def test_favourites_need_login(client):
    assert client.get("/api/favourites").status_code == 401


def test_model_report_without_training(client):
    body = client.get("/api/model").get_json()
    assert body["trained"] is False and body["report"] is None
    assert body["active_model"].startswith("Logistic")


def test_logged_in_user_skips_login_page(client):
    register(client)
    assert client.get("/login").headers["Location"].endswith("/dashboard")
