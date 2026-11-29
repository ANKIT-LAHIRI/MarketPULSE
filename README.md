<div align="center">

# MarketPULSE

**Real-time stock insights, trends and alerts, with an honest next-day forecast.**

[![tests](https://github.com/ANKIT-LAHIRI/MarketPULSE/actions/workflows/tests.yml/badge.svg)](https://github.com/ANKIT-LAHIRI/MarketPULSE/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

MarketPULSE is a full-stack web application that predicts the **direction** of a stock's next-day close with a stacked LSTM trained on price history and technical indicators. It serves the prediction through a Flask dashboard with watchlists, interactive charts, alerts, a news feed and a model report that compares the LSTM against a naive baseline.

> **Not investment advice.** Measured next-day directional accuracy is **52.93%**, only marginally above a coin flip. That is what honest short-horizon price prediction looks like. See [Results](#results) and [Limitations](#limitations).

![Dashboard](docs/screenshots/dashboard.png)

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [The model](#the-model)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [API](#api)
- [Project structure](#project-structure)
- [Results](#results)
- [Limitations](#limitations)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [References](#references)
- [License & disclaimer](#license--disclaimer)

---

## Features

| Feature | Description |
|---|---|
| **Next-day direction prediction** | A stacked LSTM outputs P(next close > today's close) from the last 60 trading days. |
| **Trading signal** | The probability maps to **Buy** (≥ 0.55), **Sell** (≤ 0.45) or **Hold**; thresholds are configurable. |
| **Interactive charts** | Price with 20/50-day moving averages and RSI(14), over 1M / 3M / 6M / 1Y / 5Y. |
| **Watchlist** | Star any ticker (US or Indian, e.g. `RELIANCE.NS`); see price and signal for each at a glance. |
| **Alerts** | Breakouts above/below the 20-day range, MACD trend reversals, and volatility spikes on watchlist tickers. |
| **News feed** | Ticker headlines from NewsAPI when a key is set, otherwise from Yahoo Finance. |
| **Model report** | Test accuracy next to the always-up baseline, macro-F1, and a cumulative-return backtest vs buy-and-hold. |
| **Prediction history** | Every prediction is stored with its probability, signal and the model that produced it. |
| **Accounts** | Registration and login with hashed passwords; per-user watchlists stored in MySQL. |
| **Graceful fallback** | Without TensorFlow or a trained model, a per-ticker logistic regression keeps the app usable and is labelled as such. |
| **Offline demo mode** | `MARKETPULSE_MOCK=1` serves synthetic prices, so the app runs without internet access. |

<table>
  <tr>
    <td><img src="docs/screenshots/landing.png" alt="Landing page with live forecast" /></td>
  </tr>
</table>

<sub>Screenshots taken in offline demo mode (synthetic prices).</sub>

---

## Architecture

Three loosely coupled layers, so the model can be retrained and swapped without touching the UI.

```
┌─────────────────────────────────────────────────────────────┐
│  PRESENTATION  ·  Jinja templates, CSS, vanilla JS, Chart.js│
│  landing · auth · dashboard · charts · news · alerts        │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP (JSON, CSRF-protected)
┌───────────────────────────▼─────────────────────────────────┐
│  APPLICATION  ·  Flask                                      │
│                                                             │
│   ┌────────────┐  ┌──────────────┐  ┌───────────────────┐   │
│   │  Ingest    │→ │ Feature eng. │→ │  Inference        │   │
│   │  yfinance  │  │ returns, RSI,│  │  Keras LSTM       │   │
│   │  + cache   │  │ MACD, Stoch, │  │  (or fallback)    │   │
│   └────────────┘  │ 60-day seq.  │  └─────────┬─────────┘   │
│                   └──────────────┘            ▼             │
│                   ┌──────────────┐  ┌───────────────────┐   │
│                   │ Alert rule   │  │ Signal mapper     │   │
│                   │ engine       │  │ Buy / Sell / Hold │   │
│                   └──────────────┘  └───────────────────┘   │
└───────────────────────────┬─────────────────────────────────┘
                            │ SQLAlchemy
┌───────────────────────────▼─────────────────────────────────┐
│  DATA  ·  MySQL (users, favourites, predictions)            │
│           Yahoo Finance · NewsAPI                           │
└─────────────────────────────────────────────────────────────┘
```

### Request flow

1. The user submits a ticker; it is validated against a strict pattern.
2. The backend pulls daily OHLCV history via `yfinance` (cached for 5 minutes).
3. Six stationary features are computed with the `ta` library (see below).
4. Features are scaled with the `MinMaxScaler` **fitted on the training split only**, then the latest 60-day window is fed to the LSTM.
5. The model returns P(up); it is mapped to Buy / Sell / Hold and stored in prediction history.
6. Alert rules run over the user's watchlist.

---

## The model

Binary classifier over 60-day windows. The target is the sign of the next day's close-to-close change.

```
Input  (60 timesteps × 6 features)
  ↓
LSTM(64, return_sequences=True)
  ↓  BatchNormalization  →  Dropout(0.3)
LSTM(32)
  ↓  BatchNormalization  →  Dropout(0.3)
Dense(16, activation='relu')
  ↓
Dense(1,  activation='sigmoid')     →  P(Up)
```

| Setting | Value |
|---|---|
| Sequence length | 60 trading days |
| Features | Daily return, log-volume change, high-low range, RSI(14), MACD histogram / price, Stochastic %K |
| Scaler | `MinMaxScaler`, fitted on the training split only |
| Optimizer / loss | Adam (lr 1e-3) / binary cross-entropy |
| Callbacks | `EarlyStopping` (patience 10, best weights), `ReduceLROnPlateau` |
| Split | Chronological 70 / 10 / 20 (train / validation / test), never shuffled |

**Why stationary features.** Raw prices and volumes drift over a decade, so a scaler fitted on 2015–2022 prices sees out-of-range values in the test period. Returns, ranges and bounded oscillators keep the same distribution over time.

**Why chronological splitting.** Random train/test splits on time series leak future information backwards and inflate accuracy. Treat any stock-prediction project claiming 95%+ directional accuracy as suspect.

`notebooks/marketpulse_research.py` runs the same pipeline against logistic regression, Random Forest and XGBoost baselines, with several LSTM seeds and a binomial test against the majority class.

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Web framework | Flask 3, Jinja2, Gunicorn |
| Deep learning | TensorFlow / Keras |
| ML & data | scikit-learn, pandas, NumPy, `ta` |
| Market data | Yahoo Finance (`yfinance`), NewsAPI (optional) |
| Database | MySQL 8 via SQLAlchemy (SQLite for local development) |
| Frontend | HTML5, CSS3, vanilla JavaScript, Chart.js |
| Tooling | pytest, Ruff, GitHub Actions, Docker / Docker Compose |
| Research | Google Colab / Jupyter, XGBoost, Gemini API |

---

## Getting started

### Option A: Docker Compose (app + MySQL)

```bash
git clone https://github.com/ANKIT-LAHIRI/MarketPULSE.git
cd MarketPULSE
docker compose up --build
```

Open `http://localhost:8000`. Tables are created automatically on first start.

### Option B: Local Python

```bash
git clone https://github.com/ANKIT-LAHIRI/MarketPULSE.git
cd MarketPULSE

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then edit FLASK_SECRET_KEY (and MySQL settings if used)
python train.py --ticker TSLA     # trains the LSTM, writes models/
flask --app app run --debug
```

Open `http://127.0.0.1:5000`.

- **No MySQL?** Leave `MYSQL_HOST` empty and the app uses a local SQLite file.
- **No trained model yet?** The app still runs on the logistic-regression fallback. `GET /healthz` shows which model is active.
- **No internet?** `MARKETPULSE_MOCK=1 flask --app app run` serves synthetic prices.

### Training options

```bash
python train.py --ticker TSLA --start 2015-01-01 --end 2026-07-01 --epochs 60
```

Training prints test accuracy, macro-F1, the majority-class baseline and the test-window backtest, and saves `models/lstm_model.keras`, `models/scaler.pkl` and `models/lstm_model.json` (the report shown on the dashboard).

---

## Configuration

Settings come from environment variables or a `.env` file (never committed). See `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `FLASK_SECRET_KEY` | random per start | Session signing key. **Set this**, or sessions reset on restart. |
| `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` | — | MySQL connection; SQLite is used when `MYSQL_HOST` is empty. |
| `DATABASE_URL` | — | Full SQLAlchemy URL; overrides the MySQL settings. |
| `NEWS_API_KEY` | — | NewsAPI key; Yahoo Finance headlines are used without it. |
| `MODEL_PATH`, `SCALER_PATH` | `models/…` | Trained artefacts. |
| `BUY_THRESHOLD`, `SELL_THRESHOLD` | 0.55, 0.45 | Signal mapping. |
| `RATE_LIMIT_PER_MIN` | 60 | API requests per IP per minute. |
| `CACHE_TTL` | 300 | Seconds to cache market data. |
| `MARKETPULSE_MOCK` | 0 | 1 = synthetic prices (offline demo, tests). |
| `SESSION_COOKIE_SECURE` | false | Set true when served over HTTPS. |

---

## API

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/api/quote/<ticker>` | – | Latest close and daily change |
| GET | `/api/predict/<ticker>` | – | P(up), direction, Buy/Sell/Hold, model used |
| GET | `/api/history/<ticker>?period=6mo` | – | Close, SMA20/50, RSI, MACD for charts (`1mo` … `5y`) |
| GET | `/api/predictions/<ticker>` | – | Stored prediction history |
| GET | `/api/news?ticker=` | – | Headlines |
| GET | `/api/model` | – | Active model and training report (accuracy, baseline, backtest) |
| GET / POST | `/api/favourites` | ✓ | List / add watchlist tickers |
| DELETE | `/api/favourites/<ticker>` | ✓ | Remove from watchlist |
| GET | `/api/alerts` | ✓ | Alerts for the watchlist |
| GET | `/healthz` | – | Health check and active model |

Example (values illustrative):

```bash
curl http://127.0.0.1:5000/api/predict/AAPL
```

```json
{
  "ticker": "AAPL",
  "as_of": "2026-11-27",
  "probability_up": 0.5151,
  "direction": "UP",
  "recommendation": "HOLD",
  "confidence": 0.0302,
  "model": "Stacked LSTM",
  "quote": { "price": 113.47, "change": 0.14, "change_pct": 0.12 }
}
```

State-changing requests require the `X-CSRF-Token` header; the pages send it automatically.

### Security

Passwords hashed with Werkzeug (scrypt/PBKDF2) · CSRF tokens on every form and API write · session rotation on login · open-redirect protection · strict ticker validation · per-IP rate limiting · Content-Security-Policy, `X-Frame-Options` and `nosniff` headers · all user-visible data rendered with `textContent`, never `innerHTML`.

---

## Project structure

```
MarketPULSE/
├── app.py                  # Flask app factory, routes, security middleware
├── train.py                # LSTM training: writes model, scaler and report
├── src/
│   ├── config.py           # Settings from environment / .env
│   ├── data.py             # yfinance ingestion, validation, caching, news
│   ├── features.py         # Feature engineering shared by training and inference
│   ├── model.py            # LSTM definition, save / load, training report
│   ├── predict.py          # Inference, fallback model, Buy/Sell/Hold mapping
│   ├── alerts.py           # Alert rule engine
│   └── db.py               # SQLAlchemy data layer (MySQL / SQLite)
├── templates/              # base, index, auth, dashboard, error
├── static/                 # CSS, JS (app, home, dashboard), vendored Chart.js
├── tests/                  # pytest suite, runs offline
├── notebooks/
│   ├── marketpulse_research.py   # LSTM vs LR / RF / XGBoost baselines, multi-seed
│   └── gemini_sentiment.py       # Gemini headline-sentiment benchmark
├── docs/screenshots/
├── models/                 # Trained artefacts (gitignored)
├── Dockerfile · docker-compose.yml
├── requirements.txt · requirements-dev.txt · pyproject.toml
└── .github/workflows/tests.yml
```

---

## Results

Capstone evaluation on a held-out chronological test window of **512 trading days (TSLA)**.

**Next-day directional accuracy: 52.93%**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Down / Flat | 0.51 | 0.55 | 0.53 | 245 |
| Up | 0.55 | 0.51 | 0.53 | 267 |
| **Macro avg** | **0.53** | **0.53** | **0.53** | **512** |

**Reading these numbers honestly.** Up days are 52.1% of the test set, so a model that always predicted "Up" would score about 52.1%. The LSTM's 52.93% is roughly **0.8 percentage points above that naive baseline**, an edge within the range of noise for one ticker and one test window.

The backtest shows the directional strategy tracking or modestly beating buy-and-hold, but it is **frictionless**: no brokerage fees, spread, slippage or taxes, any of which would likely erase an edge this thin.

That the number is barely above chance is not a bug. It is the expected result for next-day forecasting from price history alone, consistent with the weak-form Efficient Market Hypothesis [1]. To reproduce or update these figures for the current feature set, run `python train.py`; the dashboard's model report always shows the numbers for the model actually deployed.

---

## Limitations

- **The edge is not established.** One ticker and one test window is not evidence of a durable signal; that needs multiple tickers, walk-forward validation and confidence intervals.
- **Frictionless backtest.** No transaction costs, spread, slippage or market impact.
- **Single-ticker training.** The LSTM is trained on one ticker and applied to others through scale-free features; per-ticker models would be more faithful.
- **No regime-shift handling.** No drift detection or scheduled retraining.
- **Sentiment is not a model input.** News is displayed but not used as a feature; the Gemini benchmark in `notebooks/` is the first step toward that.
- **Data quality.** Yahoo Finance has occasional gaps and adjustment quirks, with no point-in-time guarantee.
- **The model cannot see events.** Earnings surprises, macro announcements and geopolitical shocks dominate short-horizon moves.
- **Single-instance state.** The rate limiter and data cache live in process memory; a multi-server deployment would need Redis.

---

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The suite runs offline on synthetic prices, without TensorFlow, and runs on every push via GitHub Actions.

| Area | What is tested |
|---|---|
| Data & features | Ticker validation (injection attempts rejected), no look-ahead in features, signal mapping, alert format |
| API | Quote, predict, history, prediction log, news, model report, health, invalid input → 400 |
| Auth | Register, login, duplicate users, wrong password, logout, login-required routes |
| Security | CSRF enforcement, open-redirect protection, security headers |
| Watchlist | Add, duplicate add, list with signals, alerts, remove |

---

## Roadmap

- [x] Leakage-free training pipeline with baseline comparison
- [x] Flask dashboard with watchlist, alerts, news and model report
- [x] Docker Compose deployment with MySQL
- [x] CI with linting and tests
- [ ] **News sentiment as a feature**, building on the Gemini benchmark
- [ ] **Walk-forward validation** across multiple tickers, with confidence intervals
- [ ] **Cost-aware backtesting** with fees and slippage
- [ ] **Alternative architectures**: GRU, attention-LSTM, Temporal Convolutional Networks, Transformers
- [ ] **Email / push alert delivery**
- [ ] **Scheduled retraining** with drift monitoring

---

## References

1. Fama, E. F. (1970). *Efficient Capital Markets: A Review of Theory and Empirical Work.* Journal of Finance, 25(2), 383–417.
2. Patel, J., Shah, S., Thakkar, P., & Kotecha, K. (2015). *Predicting Stock Market Index Using Fusion of Machine Learning Techniques.* Expert Systems with Applications, 42(4), 2162–2172.
3. Bhandari, H. N., Rimal, B., Pokharel, S., & Ghimire, A. (2022). *Predicting Stock Market Index Using LSTM Models.* Applied Soft Computing.
4. Zhang, J., Wang, X., Li, Y., & Chen, W. (2024). *A Hybrid Wavelet–ARIMA–LSTM Approach for Stock Market Forecasting.* Applied Soft Computing.
5. Bollen, J., Mao, H., & Zeng, X. (2011). *Twitter Mood Predicts the Stock Market.* Journal of Computational Science, 2(1), 1–8.
6. Zou, J., Han, Y., Li, X., Wang, Z., & Liu, H. (2022). *Stock Market Prediction via Deep Learning Techniques: A Comprehensive Survey.* IEEE Access.
7. Nabipour, M., Nayyeri, P., Jabani, H., Shahab, S., & Mosavi, A. (2020). *Deep Learning Applications for Stock Market Prediction.* IEEE Access, 8, 159438–159447.

---

## License & disclaimer

Released under the [MIT License](LICENSE).

**Financial disclaimer.** MarketPULSE is a research and learning project. Its predictions are statistical estimates with accuracy barely above chance and do not constitute financial, investment or trading advice. No liability is accepted for any loss arising from its use.

**Author:** Ankit Lahiri · B.Tech CSE, 2026
