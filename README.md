# MarketPULSE

[![tests](https://github.com/ANKIT-LAHIRI/MarketPULSE/actions/workflows/tests.yml/badge.svg)](https://github.com/ANKIT-LAHIRI/MarketPULSE/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A Flask web app that predicts whether a stock will close higher tomorrow, using a stacked LSTM trained on price history and technical indicators. It started as my final-year capstone project.

**Live demo:** https://marketpulse-tjb7.onrender.com (free plan, so the first load after it's been idle can take up to a minute)

In my capstone evaluation on TSLA it got **52.93%** directional accuracy. Predicting "up" every day gets about 52.1% on the same days, so the model is barely better than guessing. I kept that front and centre because it's the honest result, and most stock-prediction projects that show 90%+ accuracy have data leakage somewhere.

![Dashboard](docs/screenshots/dashboard.png)

## What it does

- Predicts P(close goes up tomorrow) for any Yahoo Finance ticker (NSE stocks like `RELIANCE.NS` work too) and maps it to Buy / Sell / Hold
- Price chart with 20/50-day moving averages and RSI
- Login and a watchlist saved in MySQL
- Alerts for 20-day breakouts, MACD crossovers and volatility spikes on watchlist stocks
- News headlines (NewsAPI if you have a key, otherwise Yahoo Finance)
- A model report: test accuracy vs the baseline, and a backtest against buy-and-hold

If TensorFlow or the trained model isn't there, the app falls back to a logistic regression trained per ticker, so it still runs. Every prediction says which model produced it.

## How the model works

Input is the last 60 trading days, with 6 features per day: daily return, change in log volume, (high − low) / close, RSI(14), MACD histogram / price and Stochastic %K.

```
LSTM(64) → BatchNorm → Dropout(0.3)
LSTM(32) → BatchNorm → Dropout(0.3)
Dense(16, relu) → Dense(1, sigmoid)
```

Adam, binary cross-entropy, early stopping on the validation set.

My first version used raw Close and Volume as features. TSLA's price in the test period was far outside the range the scaler had seen in training, so I switched to returns and bounded indicators, which don't drift over the years.

The split is chronological (70/10/20 train/val/test, no shuffling) and the scaler is fit on the training rows only. A random split on time-series data lets the model see the future, and that's where most of the inflated accuracy numbers online come from.

`notebooks/marketpulse_research.py` runs the same setup against logistic regression, Random Forest and XGBoost, trains the LSTM with several seeds, and runs a binomial test against the majority class.

## Results (TSLA, 512 test days)

| | Precision | Recall | F1 | Days |
|---|---|---|---|---|
| Down / flat | 0.51 | 0.55 | 0.53 | 245 |
| Up | 0.55 | 0.51 | 0.53 | 267 |
| Macro avg | 0.53 | 0.53 | 0.53 | 512 |

Accuracy is 52.93% against 52.1% for always predicting "up". A 0.8-point edge on one stock and one test window is within noise. The long-or-cash backtest roughly tracks buy-and-hold, but it ignores fees and slippage, which would probably wipe out an edge this small.

`python train.py` prints these numbers for whatever you train, and the dashboard shows the report for the model that's actually loaded.

## Running it

On Render (free plan): click the button and sign in. It reads `render.yaml`, builds and deploys.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ANKIT-LAHIRI/MarketPULSE)

The free plan has 512 MB RAM, which isn't enough for TensorFlow, so the deployed version uses the fallback model. For accounts that survive restarts, set `DATABASE_URL` to a free Postgres database (e.g. from neon.tech).

With Docker (app + MySQL):

```bash
git clone https://github.com/ANKIT-LAHIRI/MarketPULSE.git
cd MarketPULSE
docker compose up --build
```

Then open http://localhost:8000.

Without Docker:

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # set FLASK_SECRET_KEY at least
python train.py --ticker TSLA   # optional, saves the model to models/
flask --app app run --debug
```

- Leave `MYSQL_HOST` empty in `.env` and it uses SQLite instead, so you don't need MySQL to try it.
- `MARKETPULSE_MOCK=1` runs it on synthetic prices with no internet. The screenshots were taken this way.
- Other settings are listed in `.env.example`.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/predict/<ticker>` | probability, direction, signal, model used |
| `GET /api/quote/<ticker>` | last close and daily change |
| `GET /api/history/<ticker>?period=6mo` | close, SMAs, RSI, MACD for the charts |
| `GET /api/news?ticker=` | headlines |
| `GET /api/model` | which model is loaded and its test report |
| `GET/POST/DELETE /api/favourites` | watchlist (login required) |
| `GET /api/alerts` | alerts for the watchlist (login required) |

POST and DELETE requests need the CSRF token in an `X-CSRF-Token` header; the pages send it automatically. Passwords are hashed, ticker input is validated, and there's a basic per-IP rate limit and a Content-Security-Policy header.

## Project layout

```
app.py          routes and auth
train.py        trains the LSTM, saves model + scaler + report to models/
src/
  data.py       yfinance download, caching, ticker validation, news
  features.py   feature engineering (shared by training and the app)
  model.py      LSTM definition, save/load
  predict.py    inference, fallback model, Buy/Sell/Hold
  alerts.py     alert rules
  db.py         SQLAlchemy tables and queries
templates/, static/   frontend
tests/          pytest, runs offline
notebooks/      research scripts (baseline comparison, Gemini sentiment test)
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

They also run on every push through GitHub Actions. The tests use synthetic prices and the fallback model, so they don't need internet or TensorFlow.

## Limitations and what's next

- The model is trained on one stock and applied to others. Per-ticker models, or walk-forward validation across many tickers, would show whether there's any real edge.
- News is shown but not used as a model input. `notebooks/gemini_sentiment.py` is where I started testing LLM sentiment labels on financial headlines.
- The backtest has no transaction costs.
- The rate limiter and cache are in-memory; running it on several servers would need Redis.

Next I'd like to try GRU and attention models, walk-forward validation, cost-aware backtesting, and emailing alerts.

## References

1. Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. *Journal of Finance*, 25(2).
2. Bhandari, H. N. et al. (2022). Predicting Stock Market Index Using LSTM Models. *Applied Soft Computing*.
3. Patel, J. et al. (2015). Predicting Stock Market Index Using Fusion of Machine Learning Techniques. *Expert Systems with Applications*, 42(4).
4. Bollen, J., Mao, H., & Zeng, X. (2011). Twitter Mood Predicts the Stock Market. *Journal of Computational Science*, 2(1).

## License

MIT. This is a learning project, not financial advice. The predictions are barely better than a coin flip, so please don't trade on them.

Ankit Lahiri, B.Tech CSE 2026
