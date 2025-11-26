🚀 AI Forex Trading Bot with Flask, MT5 & Dramatiq

This project is a fully automated AI-powered trading system built with Python, MetaTrader 5, XGBoost, Flask, and Dramatiq workers.
It allows users to run machine-learning based backtests directly from a browser and view detailed trade logs.

📌 Features
✔ Machine Learning Models (Buy & Sell)

Uses:

XGBoost classifiers

Shared StandardScaler

Auto-calibrated thresholds

EV-based optimization

15+ technical indicators (RSI, MACD, ATR, ADX, Momentum, SMAs, Displacement metrics)

✔ MT5 Integration

Fetches historical data

Trains models

Runs advanced backtests

Supports live trading logic

✔ Dramatiq Background Workers

Heavy backtests run asynchronously

Redis used as message broker

No UI freeze or server blocking

✔ Flask Web App

User inputs backtest parameters

Browser-based interface

Task status polling

Full trade logs displayed

✔ Clean Web UI

Located in Static/ folder:

index.html

style.css
Beautiful minimal interface for the backtest UI.

📁 Project Structure
TRADING BOT/
│
├── app.py              # Flask API + Dramatiq task manager
├── livetrading.py      # Core ML models, indicators, backtesting & live trading logic
├── saved_models/       # Scaler + trained XGBoost models
├── Static/
│   ├── index.html      # Web interface
│   └── style.css       # UI styling


🔧 How It Works
1. User submits a backtest request

From the browser UI (index.html), the user enters:

Symbol (XAUUSD by default)

Number of candles

TP / SL pips

Optional MT5 credentials

Flask receives the request and hands it over to the Dramatiq worker.

2. Dramatiq worker begins processing

Inside run_backtest_task:

MT5 initializes

Data is fetched

Indicators added

Labels generated

Models trained or loaded

Thresholds auto-tuned

Backtest executed

All results are saved in the SQLite database.

3. User sees the results

The browser polls /api/task_status/<task_id> until finished.
When complete, /api/backtest_results/<task_id> returns:

Final balance

Max drawdown

Total trades

Buy/Sell thresholds used

Every trade (entry, exit, profit)

🧠 Machine Learning Overview
Indicators used:

RSI

MACD + Signal + Histogram

ATR

ADX

Momentum

SMAs

Distances from yesterday’s high/low

Hour-based features

Labels:

Buy = TP hit before SL within N future candles

Sell = TP hit before SL within N future candles

Model training:

Time-aware split

Shared scaler

Model caching (joblib)

EV-based threshold tuning

🏃 Running the Project Locally
1. Install dependencies
pip install -r requirements.txt

2. Start Redis (for Dramatiq)

Windows (Memurai):

net start memurai


Linux/Mac:

redis-server

3. Start the Dramatiq worker
dramatiq app

4. Run the Flask app
python app.py


Open in browser:

http://localhost:5000

🛠 Technologies Used

Python

Flask

Dramatiq

Redis / Memurai

MetaTrader 5

XGBoost

Pandas / NumPy

TA-Lib

SQLite

HTML / CSS / JS

📜 License

This project is free for educational & portfolio use.

👤 Author

Soumya Chatterjee
AI Trading Developer & Product Manager
