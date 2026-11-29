"""MarketPULSE: Flask entry point and routes.

Run:   flask --app app run --debug
Demo without internet:  MARKETPULSE_MOCK=1 flask --app app run --debug
"""

import logging
import secrets
import time
from collections import defaultdict, deque
from functools import wraps

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from src import alerts as alert_engine
from src.config import Config
from src.data import DataError, clean_ticker, get_news, get_prices, get_quote
from src.db import Database
from src.features import indicators
from src.model import read_meta
from src.predict import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)

    db = Database(app.config["DATABASE_URL"])
    db.create_all()
    predictor = Predictor(
        app.config["MODEL_PATH"], app.config["SCALER_PATH"], app.config["SEQ_LENGTH"],
        app.config["BUY_THRESHOLD"], app.config["SELL_THRESHOLD"],
        mock=app.config["MOCK_DATA"], ttl=app.config["CACHE_TTL"])
    app.extensions["db"], app.extensions["predictor"] = db, predictor
    mock, ttl = app.config["MOCK_DATA"], app.config["CACHE_TTL"]

    # ------------------------------------------------------------ security
    hits: dict[str, deque] = defaultdict(deque)
    last_logged: dict[tuple, float] = {}           # (ticker, model) -> time of last stored prediction

    @app.before_request
    def before():
        g.user = db.get_user(session["user_id"]) if "user_id" in session else None
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)

        if request.path.startswith("/api/"):                 # simple per-IP rate limit
            limit = app.config["RATE_LIMIT_PER_MIN"]
            now, q = time.time(), hits[request.remote_addr or "?"]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                return jsonify(error="Too many requests. Try again in a minute."), 429
            q.append(now)

        if request.method in {"POST", "PUT", "DELETE"}:
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
            if not token or not secrets.compare_digest(token, session["csrf"]):
                if request.path.startswith("/api/"):
                    return jsonify(error="Invalid or missing CSRF token."), 400
                abort(400)

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        return resp

    @app.context_processor
    def inject():
        return {"csrf_token": session.get("csrf", ""), "current_user": g.get("user")}

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                if request.path.startswith("/api/"):
                    return jsonify(error="Login required."), 401
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)
        return wrapped

    def ticker_or_400(raw):
        try:
            return clean_ticker(raw)
        except DataError as e:
            abort(400, description=str(e))

    # --------------------------------------------------------------- pages
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/dashboard")
    @login_required
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user is not None:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            if not (3 <= len(username) <= 64) or not username.replace("_", "").isalnum():
                flash("Username must be 3-64 letters, numbers or underscores.", "error")
            elif email and ("@" not in email or len(email) > 255):
                flash("Enter a valid email address.", "error")
            elif len(password) < 8:
                flash("Password must be at least 8 characters.", "error")
            else:
                uid = db.create_user(username, email, generate_password_hash(password))
                if uid is None:
                    flash("That username or email is already registered.", "error")
                else:
                    session.clear()
                    session["user_id"] = uid
                    return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user is not None:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            user = db.get_user_by_username(request.form.get("username", "").strip())
            if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
                session.clear()                                    # prevent session fixation
                session["user_id"] = user["id"]
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard"))
            flash("Wrong username or password.", "error")
        return render_template("auth.html", mode="login")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("index"))

    # ----------------------------------------------------------------- API
    @app.get("/api/quote/<ticker>")
    def api_quote(ticker):
        return jsonify(get_quote(ticker_or_400(ticker), mock=mock, ttl=60))

    @app.get("/api/predict/<ticker>")
    def api_predict(ticker):
        t = ticker_or_400(ticker)
        try:
            result = predictor.predict(t)
        except ValueError as e:
            return jsonify(error=str(e)), 422
        result["quote"] = get_quote(t, mock=mock, ttl=60)
        key, now = (t, result["model"]), time.time()
        if now - last_logged.get(key, 0) >= app.config["PREDICTION_LOG_INTERVAL"]:
            try:
                db.log_prediction(result)
                last_logged[key] = now
            except Exception:                                      # logging must never break a prediction
                app.logger.exception("Could not store prediction")
        return jsonify(result)

    @app.get("/api/history/<ticker>")
    def api_history(ticker):
        t = ticker_or_400(ticker)
        period = request.args.get("period", "6mo")
        df = indicators(get_prices(t, "2y" if period in {"1mo", "3mo", "6mo", "1y"} else period,
                                   mock=mock, ttl=ttl))
        days = {"1mo": 22, "3mo": 66, "6mo": 130, "1y": 260}.get(period)
        if days:
            df = df.tail(days)
        df = df.round(4).astype(object).where(df.notna(), None)
        return jsonify(ticker=t, dates=[d.strftime("%Y-%m-%d") for d in df.index],
                       **{c: df[c].tolist() for c in df.columns})

    @app.get("/api/predictions/<ticker>")
    def api_prediction_history(ticker):
        return jsonify(db.prediction_history(ticker_or_400(ticker)))

    @app.get("/api/news")
    def api_news():
        raw = request.args.get("ticker")
        t = ticker_or_400(raw) if raw else None
        return jsonify(get_news(t, app.config["NEWS_API_KEY"], mock=mock))

    @app.get("/api/favourites")
    @login_required
    def api_favourites():
        rows = []
        for t in db.list_favourites(g.user["id"]):
            item = {"ticker": t}
            try:
                item.update(quote=get_quote(t, mock=mock, ttl=60))
                p = predictor.predict(t)
                item.update(probability_up=p["probability_up"], direction=p["direction"],
                            recommendation=p["recommendation"])
            except (DataError, ValueError) as e:
                item["error"] = str(e)
            rows.append(item)
        return jsonify(rows)

    @app.post("/api/favourites")
    @login_required
    def api_add_favourite():
        t = ticker_or_400((request.get_json(silent=True) or {}).get("ticker", ""))
        get_quote(t, mock=mock, ttl=60)                             # reject tickers with no data
        added = db.add_favourite(g.user["id"], t)
        return jsonify(ticker=t, added=added), 201 if added else 200

    @app.delete("/api/favourites/<ticker>")
    @login_required
    def api_remove_favourite(ticker):
        removed = db.remove_favourite(g.user["id"], ticker_or_400(ticker))
        return jsonify(removed=removed), 200 if removed else 404

    @app.get("/api/alerts")
    @login_required
    def api_alerts():
        out = []
        for t in db.list_favourites(g.user["id"]):
            try:
                out.extend(alert_engine.evaluate(t, get_prices(t, "1y", mock=mock, ttl=ttl)))
            except DataError:
                continue
        return jsonify(out)

    @app.get("/api/model")
    def api_model():
        meta = read_meta(app.config["MODEL_PATH"])
        return jsonify(active_model=predictor.model_name, trained=meta is not None, report=meta)

    @app.get("/favicon.ico")
    def favicon():
        return redirect(url_for("static", filename="favicon.svg"), code=301)

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok", model=predictor.model_name, mock_data=mock)

    # -------------------------------------------------------------- errors
    @app.errorhandler(DataError)
    def data_error(e):
        return jsonify(error=str(e)), 404

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(405)
    def http_error(e):
        if request.path.startswith("/api/"):
            return jsonify(error=e.description), e.code
        return render_template("error.html", code=e.code, message=e.description), e.code

    @app.errorhandler(500)
    def server_error(e):
        app.logger.exception("Unhandled error")
        if request.path.startswith("/api/"):
            return jsonify(error="Internal server error."), 500
        return render_template("error.html", code=500, message="Something went wrong."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
