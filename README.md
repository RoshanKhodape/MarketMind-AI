# MarketMind AI — 15-Minute Market Research Dashboard

A Flask web application for educational market analysis of **NIFTY 50, BANKNIFTY and SENSEX**. The main dashboard uses completed 15-minute candles and a four-candle direction horizon. It is a research/portfolio project, not a live-trading system.

## Included features

- User registration, login, logout and password hashing.
- Admin login, user status management and platform activity summary.
- SQLite by default; PostgreSQL supported through `DATABASE_URL`.
- 15-minute candlesticks with volume, EMA 20/50 overlays, RSI and MACD indicator charts, support/resistance range, and ATR.
- Calibrated probability estimates and BUY / SELL / NO TRADE decision display.
- ATR-based illustrative stop/target and synthetic quantity estimate.
- Saved analysis history and responsive dark dashboard.
- Separate daily research modules: technical indicators, baseline/LSTM forecasting, risk management.
- Walk-forward validation and model comparison scripts.

## Main 15-minute signal design

| Setting | Value |
|---|---:|
| Candle interval | 15 minutes |
| Prediction horizon | 4 candles |
| BUY | calibrated P(UP) >= 60% |
| SELL | calibrated P(UP) <= 40% |
| Otherwise | NO TRADE |
| NIFTY 50 / SENSEX | Random Forest + Platt calibration |
| BANKNIFTY | Calibrated last-return baseline |

The BANKNIFTY branch is a calibrated baseline, **not a trained machine-learning model**. The daily LSTM is kept separate and is not used by the main 15-minute dashboard.

## Requirements

- Python 3.10 or newer (Python 3.11 recommended).
- Internet connection for Yahoo Finance market data.
- Windows, macOS or Linux.

## Run locally (Windows PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set a long random `SECRET_KEY`. For local development keep `COOKIE_SECURE=0`. Set `ADMIN_NAME`, `ADMIN_EMAIL` and `ADMIN_PASSWORD` in `.env` before running:

```powershell
flask --app app create-admin
python app.py
```

Open `http://127.0.0.1:5000`. Use a unique admin password of at least 14 characters. Normal users can register from the home page.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env, then:
flask --app app create-admin
python app.py
```

## Database

The app creates its tables automatically on first start. By default it uses `instance/stock_platform.db`.

The supplied source archive contained two different SQLite database copies. To avoid silently choosing the wrong user/account history, this cleaned package intentionally starts with a fresh database. Your original uploaded ZIP remains unchanged. If you need old accounts/history, back up the correct database and set `DATABASE_URL` to its location before launching. Do not commit `.db` files or `.env` to GitHub.

For PostgreSQL, set for example:

```text
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DATABASE
```

## Create an administrator

Set `ADMIN_NAME`, `ADMIN_EMAIL` and `ADMIN_PASSWORD` in `.env`, then run:

```bash
flask --app app create-admin
```

The command refuses passwords shorter than 14 characters and will not overwrite an existing account.

## Validation and research scripts

The following commands download market data from Yahoo Finance and may take time:

```bash
python confidence_signal_validation.py --period 60d --interval 15m --horizon 4 --folds 5 --output confidence_signal_validation_15m.json
python tree_model_comparison.py --help
```

`backtest.py` is a separate research script. Read its command-line help before running it. Validation statistics and directional hit rate do not prove profitability. Include brokerage, taxes, spread, slippage, fills, execution timing and out-of-sample periods before drawing strategy conclusions.

## Deployment notes

- **Gunicorn:** `gunicorn --workers 1 --threads 4 --timeout 120 wsgi:app`
- **PythonAnywhere:** choose Python 3.11, set the source/working directory to this project folder, install `requirements.txt` in its virtualenv, and edit the WSGI file. Add:
  ```python
  import sys
  project_home = "/home/YOUR_USERNAME/MarketMind_AI_15m_Ready"
  if project_home not in sys.path:
      sys.path.insert(0, project_home)
  from wsgi import application
  ```
  Configure a strong `SECRET_KEY`, a persistent SQLite `DATABASE_URL` (or PostgreSQL URL), and `COOKIE_SECURE=1` only when HTTPS is enabled. Reload the web app after changes.
- **Docker:** `Dockerfile` and `docker-compose.yml` are included. Set `SECRET_KEY` and `POSTGRES_PASSWORD` in the deployment environment before starting. After the web container is running, create the first administrator with `docker compose exec web flask --app app create-admin` after setting the `ADMIN_NAME`, `ADMIN_EMAIL` and `ADMIN_PASSWORD` environment variables for that command.

Yahoo Finance intraday history is limited and may be delayed or unavailable. It is not exchange-licensed real-time data. Some free hosting tiers restrict outbound network calls, CPU, RAM or disk; TensorFlow/LSTM is optional and may be too heavy for low-resource hosting.

## Important limitations

- Model outputs are experimental estimates, not guaranteed probabilities or trade recommendations.
- Previous validation runs showed weak/unstable performance near chance for some markets. Keep this clearly disclosed in any portfolio presentation.
- Thresholds are fixed at 60/40; do not tune them against the final test set.
- ATR levels and quantity are illustrative synthetic index units, not exchange lot-size, margin or broker order calculations.
- The main chart displays historical closes; it is not a broker-grade execution chart.
- The project does not place orders, connect to a broker, or promise returns.

## Project structure

```text
app.py                          Flask routes, authentication and admin
live_signal.py                  Main 15m inference pipeline
intraday_config.py              15m settings and thresholds
intraday_risk.py                ATR risk levels / illustrative sizing
data_fetcher.py                 Yahoo Finance download and OHLCV cleanup
tree_model_comparison.py        Walk-forward model comparison
confidence_signal_validation.py Chronological calibration diagnostics
technical.py                    Separate daily technical indicators
lstm_model.py                   Optional daily LSTM forecaster
risk_management.py              Separate daily risk utilities
templates/                      Flask HTML templates
static/                          CSS and frontend JavaScript
instance/                        Local database directory (created automatically)
```
