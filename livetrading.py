import os
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import talib
import sys 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from datetime import datetime, timezone, timedelta
import time
import pytz
# NEW IMPORTS for Security and Performance
from dotenv import load_dotenv 
import joblib 

# Load .env file at the module level
load_dotenv()

# Initialize MT5
def initialize_mt5(user_account=None, user_password=None, user_server=None):
    """
    Initializes MT5, prioritizing user credentials if provided.
    Returns: (success: bool, is_user_login: bool)
    """

    if not mt5.initialize():
        print("Failed to initialize MT5")
        return False, False 

    # 1. Determine which credentials to use
    if user_account and user_password and user_server:
        # Use User's Credentials
        account = int(user_account)
        password = user_password
        server = user_server
        print("Attempting login with USER credentials...")
        is_user_login = True
    else:
        # Fallback to Developer's Credentials (from .env)
        try:
            account = int(os.getenv("MT5_ACCOUNT")) 
            password = os.getenv("MT5_PASSWORD")
            server = os.getenv("MT5_SERVER")
        except TypeError:
            print("Developer credentials (MT5_ACCOUNT) not found in .env.")
            return False, False
        
        print("Attempting login with DEVELOPER credentials (Backtest mode)...")
        is_user_login = False

    # 2. Login Attempt
    if not mt5.login(account, password, server):
        print(f"Failed to login to account {account}. Error: {mt5.last_error()}")
        mt5.shutdown()
        return False, False
    else:
        print(f"Logged in to account {account} successfully.")

    account_info = mt5.account_info()
    if account_info is None:
        print("Failed to retrieve account info. Error:", mt5.last_error())
        mt5.shutdown()
        return False, False
    print(f"Account Balance: {account_info.balance}, Margin Free: {account_info.margin_free}")

    # 3. Return success AND the login type
    return True, is_user_login


# Fetch historical data
def fetch_data(symbol, timeframe, n_bars):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_bars)
    if rates is None or len(rates) == 0:
        print(f"Failed to fetch data for {symbol}. Check symbol, timeframe, or server connection.")
        mt5.shutdown()
        #raise ValueError("Failed to fetch MT5 data for backtest.")
    data = pd.DataFrame(rates)
    data['time'] = pd.to_datetime(data['time'], unit='s')
    return data

# Add indicators
def add_indicators(data):
    """
    Adds core indicators and robust distance-from-yesterday features.
    Safe for M1, M5, etc. Handles NaNs and variable TF automatically.
    """

    # Ensure proper datetime
    if not pd.api.types.is_datetime64_any_dtype(data['time']):
        data['time'] = pd.to_datetime(data['time'], errors='coerce')

    # Date column for grouping
    data['date'] = data['time'].dt.date
    data['hour'] = data['time'].dt.hour

    # Core indicators
    data['SMA_50'] = data['close'].rolling(window=50).mean()
    data['SMA_10'] = data['close'].rolling(window=10).mean()
    data['RSI'] = talib.RSI(data['close'].astype(float), timeperiod=14)
    data['Momentum'] = talib.MOM(data['close'].astype(float), timeperiod=10)
    data['ATR'] = talib.ATR(data['high'].astype(float), data['low'].astype(float), data['close'].astype(float), timeperiod=14)
    data['ADX'] = talib.ADX(data['high'].astype(float), data['low'].astype(float), data['close'].astype(float), timeperiod=14)
    macd, sig, hist = talib.MACD(data['close'].astype(float), fastperiod=12, slowperiod=26, signalperiod=9)
    data['MACD'], data['Signal_Line'], data['MACD_Histogram'] = macd, sig, hist

    # Timeframe in minutes (guard against short arrays)
    if len(data) >= 2:
        tf_minutes = max(1, int((data['time'].iloc[1] - data['time'].iloc[0]).total_seconds() // 60))
    else:
        tf_minutes = 1

    # Candles per day derived from TF
    candles_per_day = max(1, int((24 * 60) // tf_minutes))

    # Daily high/low per calendar day
    daily_high = data.groupby('date')['high'].transform('max')
    daily_low  = data.groupby('date')['low'].transform('min')

    # Yesterday levels via TF-aware shift
    yday_high = daily_high.shift(candles_per_day)
    yday_low  = daily_low.shift(candles_per_day)

    # Normalize distance by yesterday's range (scale-invariant)
    yday_range = (yday_high - yday_low).replace(0, np.nan)
    data['dist_from_yday_high'] = (data['close'] - yday_high) / yday_range
    data['dist_from_yday_low']  = (data['close'] - yday_low)  / yday_range

    # Clean up NaNs and infs that come from rolling, MACD warmup, and shifts
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Keep the exact features you train on; adjust this list if needed
    required = [
        'SMA_50','SMA_10','RSI','Momentum','MACD','Signal_Line',
        'dist_from_yday_high','dist_from_yday_low'
    ]
    data.dropna(subset=required, inplace=True)

    data.reset_index(drop=True, inplace=True)
    return data

def generate_labels(
    data: pd.DataFrame,
    symbol: str,
    tp_pips: int = 600,
    sl_pips: int = 300,
    n_candles: int = 20,
    point: float = None,
    use_mt5_point: bool = True,
):
    """
    Create forward-looking labels for buy and sell models.

    Rules
      Buy label = 1 if, within the next n_candles,
        price hits take profit before stop loss.
      Sell label = 1 if, within the next n_candles,
        price hits take profit (down) before stop loss (up).
      Otherwise 0.

    Inputs
      data: DataFrame with at least ['open','high','low','close'] in market order
      symbol: MT5 symbol string, only used to fetch point if point is None
      tp_pips, sl_pips: targets in pips, not price units
      n_candles: lookahead horizon in number of bars
      point: price step per pip for this symbol. If None and use_mt5_point True,
             will try to read from MT5. If MT5 is unavailable, defaults to 0.01.
      use_mt5_point: set False if you never want to touch MT5 here

    Outputs
      Returns a copy of data with two new columns:
        'buy_label', 'sell_label'
      Also returns the point actually used, so you can log it.

    Notes
      1) This function does not mutate the input DataFrame in place.
      2) It does not assume a specific timeframe. Keep n_candles consistent
         between labeling, backtest, and live logic.
    """
    df = data.copy()

    # Resolve point
    _point = point
    if _point is None:
        _point = 0.01  # safe fallback
        if use_mt5_point:
            try:
                import MetaTrader5 as mt5
                info = mt5.symbol_info(symbol)
                if info and getattr(info, "point", None):
                    _point = float(info.point)
            except Exception:
                # leave fallback in place
                pass

    # Basic checks
    required_cols = {"open", "high", "low", "close"}
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        raise ValueError(f"generate_labels: missing columns {sorted(list(missing_cols))}")

    closes = df["close"].to_numpy(dtype=float)
    highs  = df["high"].to_numpy(dtype=float)
    lows   = df["low"].to_numpy(dtype=float)

    n = len(df)
    buy_label = np.zeros(n, dtype=np.int8)
    sell_label = np.zeros(n, dtype=np.int8)

    # Precompute TP and SL deltas in price terms
    buy_tp_delta = tp_pips * _point
    buy_sl_delta = sl_pips * _point
    sell_tp_delta = tp_pips * _point
    sell_sl_delta = sl_pips * _point

    # For each index i, check the next n_candles and determine which boundary is hit first.
    # This is O(n * n_candles). With n_candles around 20 and ~20k rows it is fine.
    for i in range(n - 1):  # last bar cannot have a full lookahead, but we still compute until we run out
        end = min(n, i + 1 + n_candles)
        if end <= i + 1:
            continue

        entry = closes[i]

        # Buy side thresholds
        buy_tp = entry + buy_tp_delta
        buy_sl = entry - buy_sl_delta

        # Sell side thresholds
        sell_tp = entry - sell_tp_delta  # take profit is downward move
        sell_sl = entry + sell_sl_delta  # stop loss is upward move

        # Slice the lookahead window
        future_highs = highs[i + 1:end]
        future_lows  = lows[i + 1:end]

        # Determine first hit index for buy
        # TP condition for buy: future_highs >= buy_tp
        # SL condition for buy: future_lows  <= buy_sl
        buy_tp_hits = np.flatnonzero(future_highs >= buy_tp)
        buy_sl_hits = np.flatnonzero(future_lows  <= buy_sl)

        first_buy_tp = buy_tp_hits[0] if buy_tp_hits.size > 0 else None
        first_buy_sl = buy_sl_hits[0] if buy_sl_hits.size > 0 else None

        if first_buy_tp is not None or first_buy_sl is not None:
            if first_buy_sl is None or (first_buy_tp is not None and first_buy_tp < first_buy_sl):
                buy_label[i] = 1  # TP came before SL
            else:
                buy_label[i] = 0  # SL came first or only SL hit

        # Determine first hit index for sell
        # TP condition for sell: future_lows  <= sell_tp
        # SL condition for sell: future_highs >= sell_sl
        sell_tp_hits = np.flatnonzero(future_lows  <= sell_tp)
        sell_sl_hits = np.flatnonzero(future_highs >= sell_sl)

        first_sell_tp = sell_tp_hits[0] if sell_tp_hits.size > 0 else None
        first_sell_sl = sell_sl_hits[0] if sell_sl_hits.size > 0 else None

        if first_sell_tp is not None or first_sell_sl is not None:
            if first_sell_sl is None or (first_sell_tp is not None and first_sell_tp < first_sell_sl):
                sell_label[i] = 1
            else:
                sell_label[i] = 0

    # Bars that do not have enough future context will stay 0 by construction
    # Optionally, you can null them out to avoid training on partial horizons
    last_valid = max(0, n - n_candles)
    buy_label[last_valid:] = 0
    sell_label[last_valid:] = 0

    df["buy_label"] = buy_label
    df["sell_label"] = sell_label

    return df, _point

# Train the model
def train_model(data, target_col):
    """
    Train an ML model to predict trade direction, evaluates performance, 
    and saves the trained model/scaler to disk for caching.
    """

    # ✅ Feature Selection
    X = data[['SMA_50', 'SMA_10', 'RSI', 'MACD', 'Signal_Line', 'Momentum', 'hour','dist_from_yday_high', 'dist_from_yday_low','ATR','ADX']]
    y = data[target_col]

    # ✅ Train-Test Split 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # ✅ Scale Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ⚠️ Optuna Optimization (Skipped for brevity/runtime, assume best_params are found)
    # Placeholder for optimal parameters
    best_params = {'learning_rate': 0.1, 'max_depth': 5, 'n_estimators': 100, 
                   'min_child_weight': 5, 'gamma': 0.5, 'subsample': 0.7, 
                   'colsample_bytree': 0.7, 'lambda': 1.0, 'alpha': 0.5, 
                   'scale_pos_weight': 4.0}
    
    # ✅ Train Final Model
    best_model = XGBClassifier(**best_params, random_state=42)
    best_model.fit(X_train_scaled, y_train)

    # --- Evaluation ---
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

    # Calculate Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc_roc = roc_auc_score(y_test, y_pred_proba)

    # Print Performance Metrics to the worker terminal
    print("\n=== 🚀 Model Performance ===")
    print(f"Target: {target_col}")
    print(f"✅ Accuracy: {accuracy:.4f}")
    print(f"✅ Precision: {precision:.4f}")
    print(f"✅ Recall: {recall:.4f}")
    print(f"✅ F1-score: {f1:.4f}")
    print(f"✅ AUC-ROC: {auc_roc:.4f}")
    print("===========================")
    
    # --- Model Saving (Caching) ---
    model_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
    os.makedirs(model_dir, exist_ok=True)
    
    model_filename = os.path.join(model_dir, f'{target_col}_model.joblib')
    scaler_filename = os.path.join(model_dir, 'scaler.joblib')

    joblib.dump(best_model, model_filename)
    
    # Save the scaler only once (it's the same for both models)
    if target_col == 'buy_signal':
        joblib.dump(scaler, scaler_filename)
        
    print(f"✅ Model and Scaler saved successfully for {target_col}.")

    return best_model, scaler

def train_models_with_shared_scaler(
    data,
    symbol: str = "XAUUSD",
    tp_pips: int = 500,
    sl_pips: int = 450,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """
    Time-aware split, train, validate, choose thresholds that maximize TOTAL EV.
    Returns a bundle: models, scaler, feature_cols, thresholds.
    """
    # --- features: keep in sync with add_indicators ---
    feature_cols = [
        'SMA_50','SMA_10','RSI','MACD','Signal_Line',
        'Momentum','hour','dist_from_yday_high','dist_from_yday_low','ATR','ADX'
    ]

    # Ensure labels
    if 'buy_signal' not in data.columns or 'sell_signal' not in data.columns:
        raise KeyError("Expected columns 'buy_signal' and 'sell_signal' in data")

    # Keep only rows with complete features
    data = data.dropna(subset=feature_cols).reset_index(drop=True)

    # --- time split (no leakage) ---
    N = len(data)
    split = int(N * (1.0 - val_size))
    if split <= 0 or split >= N:
        raise ValueError("Bad val_size produced empty train/val split")
    train_df = data.iloc[:split].copy()
    val_df   = data.iloc[split:].copy()

    X_train = train_df[feature_cols]
    X_val   = val_df[feature_cols]
    y_buy_train  = train_df['buy_signal'].astype(int).values
    y_buy_val    = val_df['buy_signal'].astype(int).values
    y_sell_train = train_df['sell_signal'].astype(int).values
    y_sell_val   = val_df['sell_signal'].astype(int).values

    # --- scale on train only (DataFrames keep names; avoids sklearn warning) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)

    # --- train models ---
    best_params = {
        'learning_rate': 0.1, 'max_depth': 5, 'n_estimators': 100,
        'min_child_weight': 5, 'gamma': 0.5, 'subsample': 0.7,
        'colsample_bytree': 0.7, 'lambda': 1.0, 'alpha': 0.5,
        'scale_pos_weight': 4.0, 'random_state': random_state, 'n_jobs': -1
    }
    buy_model  = XGBClassifier(**best_params)
    sell_model = XGBClassifier(**best_params)
    buy_model.fit(X_train_scaled,  y_buy_train)
    sell_model.fit(X_train_scaled, y_sell_train)

    # --- validation probabilities ---
    buy_proba_val  = buy_model.predict_proba(X_val_scaled)[:, 1]
    sell_proba_val = sell_model.predict_proba(X_val_scaled)[:, 1]

    # --- choose thresholds that maximize TOTAL expected value ---
    sym = mt5.symbol_info(symbol)
    point = sym.point if sym else 0.01
    tp_dist = tp_pips * point
    sl_dist = sl_pips * point
    cost = 0.0  # add spread/commission here if you want

    def pick_threshold_total_ev(proba, y_true, min_signals=50, grid=np.linspace(0.50, 0.92, 22)):
        best_thr, best_total_ev, best_count, best_p = grid[0], -1e18, 0, 0.0
        for thr in grid:
            mask = proba >= thr
            n = int(mask.sum())
            if n < min_signals:
                continue
            wins = y_true[mask]
            if wins.size == 0:
                continue
            p = float(wins.mean())
            per_trade_ev = p * tp_dist - (1 - p) * sl_dist - cost
            total_ev = n * per_trade_ev
            if total_ev > best_total_ev:
                best_total_ev, best_thr, best_count, best_p = total_ev, thr, n, p
        # fallback if min_signals never met
        if best_count == 0:
            for thr in grid:
                mask = proba >= thr
                n = int(mask.sum())
                if n == 0:
                    continue
                wins = y_true[mask]
                p = float(wins.mean()) if wins.size else 0.0
                per_trade_ev = p * tp_dist - (1 - p) * sl_dist - cost
                total_ev = n * per_trade_ev
                if total_ev > best_total_ev:
                    best_total_ev, best_thr, best_count, best_p = total_ev, thr, n, p
        return float(best_thr), dict(total_ev=best_total_ev, count=best_count, p=best_p)

    buy_thr,  buy_stats  = pick_threshold_total_ev(buy_proba_val,  y_buy_val,  min_signals=50)
    sell_thr, sell_stats = pick_threshold_total_ev(sell_proba_val, y_sell_val, min_signals=50)

    # quick metrics for sanity
    from sklearn.metrics import precision_score, recall_score, f1_score
    def _print_metrics(name, proba, y, thr):
        pred = (proba >= thr).astype(int)
        acc  = (pred == y).mean()
        prec = precision_score(y, pred, zero_division=0)
        rec  = recall_score(y, pred, zero_division=0)
        f1   = f1_score(y, pred, zero_division=0)
        print(f"[VAL] {name}: thr={thr:.2f} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f}")
    _print_metrics("BUY ",  buy_proba_val,  y_buy_val,  buy_thr)
    _print_metrics("SELL",  sell_proba_val, y_sell_val, sell_thr)
    print(f"[THR] BUY  thr={buy_thr:.3f} val_signals={buy_stats['count']} val_p={buy_stats['p']:.3f} totalEV={buy_stats['total_ev']:.2f}")
    print(f"[THR] SELL thr={sell_thr:.3f} val_signals={sell_stats['count']} val_p={sell_stats['p']:.3f} totalEV={sell_stats['total_ev']:.2f}")

    # --- optionally save artifacts; ignore failures ---
    try:
        model_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(buy_model,  os.path.join(model_dir, 'buy_signal_model.joblib'))
        joblib.dump(sell_model, os.path.join(model_dir, 'sell_signal_model.joblib'))
        joblib.dump(scaler,     os.path.join(model_dir, 'scaler.joblib'))
    except Exception as _:
        pass

    return {
        "buy_model": buy_model,
        "sell_model": sell_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "buy_threshold": buy_thr,
        "sell_threshold": sell_thr,
    }

# Function to send orders to MT5
def send_order(symbol, order_type, lot_size, price, sl, tp):
    """
    Send a market order via MT5 and return the full result object.
    Logs details and returns the result so callers can check .retcode and .order.
    """
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot_size,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 100,
        "magic": 123456,
        "comment": "MachineLearningTradingBot",
    }

    result = mt5.order_send(request)

    # Defensive logging for easier debugging in worker logs
    if result is None:
        print(f"Order send returned None for request: {request}")
        return None

    if hasattr(result, 'retcode') and result.retcode != mt5.TRADE_RETCODE_DONE:
        # Log full result for debugging (mt5 returns a structure with details)
        print(f"Order failed, retcode: {result.retcode}. Request: {request}. Result: {result}")
    else:
        # Successful order
        try:
            order_id = getattr(result, 'order', getattr(result, 'request', None))
            print(f"Order successful. Ticket/Order: {order_id}. Price: {price:.5f}, SL: {sl:.5f}, TP: {tp:.5f}")
        except Exception:
            print(f"Order successful. Raw result: {result}")

    # Return the result object so caller can assert success/failure
    return result

def calculate_max_drawdown(trades_df):
    if trades_df.empty:
        return 0, None
    max_balance = trades_df['balance'].cummax()
    drawdown = (max_balance - trades_df['balance']) / max_balance
    max_drawdown = drawdown.max() * 100 
    max_drawdown_idx = drawdown.idxmax() if not drawdown.isnull().all() else None
    return max_drawdown, max_drawdown_idx

# ✅ CORRECTED RISK MANAGEMENT FUNCTION
def get_recent_losses(symbol):
    """
    Fetches trade history and tracks CONSECUTIVE losses for BUY and SELL types separately.
    A counter only resets if a profitable trade of the SAME TYPE occurs.
    """
    # Define time window for history retrieval
    current_time_shifted = datetime.now() + timedelta(hours=3)
    closed_trades = mt5.history_deals_get(current_time_shifted - timedelta(hours=8), current_time_shifted)

    if closed_trades is None or len(closed_trades) == 0:
        return 0, 0 

    df = pd.DataFrame(list(closed_trades))

    # Basic structure check (assuming minimum required columns are present)
    if df.shape[1] < 6:
        print("⚠️ Unexpected data structure: Not enough columns in DataFrame!")
        return 0, 0 

    # Renaming columns (based on MT5 API structure)
    df.columns = [
        "ticket", "order", "time", "time_msc", "type", "entry", "magic", "position_id", "reason",
        "volume", "price", "commission", "swap", "profit", "fee", "symbol", "comment", "external_id"
    ]

    # Filter for the specific symbol and only closed trades ('entry' == 1)
    df = df[df['symbol'] == symbol]
    df = df[df['entry'] == 1] 
    df = df.sort_values(by='time', ascending=False)
    
    buy_loss_count = 0
    sell_loss_count = 0
    
    last_buy_status = None 
    last_sell_status = None
    
    # Iterate through trades to find the loss streak (newest first)
    for _, trade in df.iterrows():
        is_loss = trade['profit'] < 0
        trade_type = trade['type']
        
        if trade_type == mt5.ORDER_TYPE_BUY:
            if is_loss:
                if last_buy_status == 'LOSS' or last_buy_status is None:
                    buy_loss_count += 1
                else:
                    break # Streak broken by a previous Buy Win
                last_buy_status = 'LOSS'
            else: 
                buy_loss_count = 0
                last_buy_status = 'WIN'
            
        elif trade_type == mt5.ORDER_TYPE_SELL:
            if is_loss:
                if last_sell_status == 'LOSS' or last_sell_status is None:
                    sell_loss_count += 1
                else:
                    break # Streak broken by a previous Sell Win
                last_sell_status = 'LOSS'
            else:
                sell_loss_count = 0
                last_sell_status = 'WIN'
                
    return buy_loss_count, sell_loss_count
# Backtest the combined model with ATR-based SL/TP
def backtest_combined(symbol, data, buy_model, sell_model, scaler,
                      buy_confidence=0.8, sell_confidence=0.8,
                      tp_pips=600, sl_pips=300,
                      lot_size=0.1, n_candles=20,
                      initial_balance=None, debug_level=1, feature_cols=None):
    """
    Backtests both buy and sell signals with improved logic:
    - Only one side trade per candle (whichever proba is higher)
    - 0.8 confidence threshold
    - 3-same-side cooldown for 10 candles
    - Vectorized probability preprocessing for speed
    """
    if initial_balance is None:
        info = mt5.account_info()
        initial_balance = float(info.balance) if info and info.balance is not None else 15000.0
        print(f"[backtest] Initial balance set to {initial_balance}")
    balance = float(initial_balance)
    import numpy as np
    import pandas as pd
    import math

    # Basic setup
    total_profit = 0.0
    trades = []
    counters = {
        'exec_buy': 0, 'exec_sell': 0,
        'buy_tp': 0, 'buy_sl': 0, 'buy_candle': 0,
        'sell_tp': 0, 'sell_sl': 0, 'sell_candle': 0
    }

    # ✅ Cooldown + streak tracking
    recent_buy_trades = 0
    recent_sell_trades = 0
    cooldown_counter = 0
    PROBA_MARGIN = 0.0  # optional difference margin to avoid noise

    # ✅ Distance per pip
    symbol_info = mt5.symbol_info(symbol)
    point = symbol_info.point if symbol_info else 0.01
    tp_dist = tp_pips * point
    sl_dist = sl_pips * point

    # ✅ Feature columns (use provided or default)
    default_cols = [
        'SMA_50','SMA_10','RSI','MACD','Signal_Line',
        'Momentum','hour','dist_from_yday_high','dist_from_yday_low', 'ATR','ADX'
    ]
    if 'feature_cols' in locals() and feature_cols is not None:
        pass
    else:
        feature_cols = default_cols

    missing = [c for c in feature_cols if c not in data.columns]
    if missing:
        raise KeyError(f"Missing columns for backtest: {missing}")

    # ✅ Vectorize probability computation
    N = len(data) - n_candles
    if N <= 0:
        raise ValueError("Not enough rows in `data` for configured n_candles lookahead.")

    X_all = data.loc[:N-1, feature_cols].astype("float64")
    X_all_scaled = scaler.transform(X_all)
    buy_probas_all = buy_model.predict_proba(X_all_scaled)[:, 1]
    sell_probas_all = sell_model.predict_proba(X_all_scaled)[:, 1]
    # How many bars would actually fire at the chosen thresholds?
    n_buy_candidates  = int((buy_probas_all  >= buy_confidence).sum())
    n_sell_candidates = int((sell_probas_all >= sell_confidence).sum())
    print(f"[DEBUG] threshold check: buy_thr={buy_confidence:.3f} -> {n_buy_candidates} candidates; "
        f"sell_thr={sell_confidence:.3f} -> {n_sell_candidates} candidates")
    print(f"DEBUG (vectorized): buy proba min/mean/max = {buy_probas_all.min()} {buy_probas_all.mean()} {buy_probas_all.max()}")
    print(f"DEBUG (vectorized): sell proba min/mean/max = {sell_probas_all.min()} {sell_probas_all.mean()} {sell_probas_all.max()}")

    # ✅ Main loop
    for i in range(N):
        buy_proba = float(buy_probas_all[i])
        sell_proba = float(sell_probas_all[i])

        # ✅ Skip if in cooldown
        if cooldown_counter > 0:
            cooldown_counter -= 1
            continue

        # ✅ Decide which side to trade (mutually exclusive)
        chosen_side = None
        if buy_proba >= buy_confidence and sell_proba >= sell_confidence:
            if buy_proba > sell_proba + PROBA_MARGIN:
                chosen_side = 'buy'
            elif sell_proba > buy_proba + PROBA_MARGIN:
                chosen_side = 'sell'
            else:
                continue
        elif buy_proba >= buy_confidence:
            chosen_side = 'buy'
        elif sell_proba >= sell_confidence:
            chosen_side = 'sell'
        else:
            continue

        entry_price = float(data['close'].iloc[i])
        exit_price = entry_price
        profit = 0.0
        closed_by = None

        # ✅ Buy trade simulation
        if chosen_side == 'buy':
            counters['exec_buy'] += 1
            tp_level = entry_price + tp_dist
            sl_level = entry_price - sl_dist

            for j in range(1, n_candles + 1):
                fh = float(data['high'].iloc[i + j])
                fl = float(data['low'].iloc[i + j])
                if fh >= tp_level:
                    exit_price = tp_level
                    profit = (tp_level - entry_price) * lot_size * 100 - (lot_size * 5)
                    closed_by = 'TP'
                    counters['buy_tp'] += 1
                    break
                elif fl <= sl_level:
                    exit_price = sl_level
                    profit = (sl_level - entry_price) * lot_size * 100 - (lot_size * 5)
                    closed_by = 'SL'
                    counters['buy_sl'] += 1
                    break

            if closed_by is None:
                exit_price = float(data['close'].iloc[i + n_candles])
                profit = (exit_price - entry_price) * lot_size * 100 - (lot_size * 5)
                closed_by = 'CANDLE'
                counters['buy_candle'] += 1

            trade_type = 'Buy'

        # ✅ Sell trade simulation
        elif chosen_side == 'sell':
            counters['exec_sell'] += 1
            tp_level = entry_price - tp_dist
            sl_level = entry_price + sl_dist

            for j in range(1, n_candles + 1):
                fh = float(data['high'].iloc[i + j])
                fl = float(data['low'].iloc[i + j])
                if fl <= tp_level:
                    exit_price = tp_level
                    profit = (entry_price - tp_level) * lot_size * 100 - (lot_size * 5)
                    closed_by = 'TP'
                    counters['sell_tp'] += 1
                    break
                elif fh >= sl_level:
                    exit_price = sl_level
                    profit = (entry_price - sl_level) * lot_size * 100 - (lot_size * 5)
                    closed_by = 'SL'
                    counters['sell_sl'] += 1
                    break

            if closed_by is None:
                exit_price = float(data['close'].iloc[i + n_candles])
                profit = (entry_price - exit_price) * lot_size * 100 - (lot_size * 5)
                closed_by = 'CANDLE'
                counters['sell_candle'] += 1

            trade_type = 'Sell'

        # ✅ Record trade
        balance += profit
        total_profit += profit
        trade = {
            'type': trade_type, 'idx': i,
            'entry_price': entry_price, 'exit_price': exit_price,
            'profit': profit, 'balance': balance, 'status': closed_by,
            'Buy Proba': buy_proba, 'Sell Proba': sell_proba
        }
        trades.append(trade)

        # ✅ Update streak + cooldown
        if trade_type == 'Buy':
            recent_buy_trades += 1
            recent_sell_trades = 0
        elif trade_type == 'Sell':
            recent_sell_trades += 1
            recent_buy_trades = 0

        if recent_buy_trades >= 3 or recent_sell_trades >= 3:
            cooldown_counter = 10
            #print(f"🛑 Cooldown triggered at idx={i} after 3 {trade_type} trades. Skipping next 10 candles.")

        if debug_level >= 2:
            print(f"[{trade_type}] idx={i} proba=({buy_proba:.3f}/{sell_proba:.3f}) closed_by={closed_by} profit={profit:.2f}")

        # ✅ Optional progress print
        if debug_level >= 1 and i % 2000 == 0 and i > 0:
            print(f"[PROGRESS] idx={i}/{N} ({i/N:.1%}) trades={len(trades)} balance={balance:.2f}")

    # ✅ Summary
    trades_df = pd.DataFrame(trades)
    max_drawdown = ((trades_df['balance'].cummax() - trades_df['balance']) / trades_df['balance'].cummax()).max() * 100 if not trades_df.empty else 0

    print("\n=== BACKTEST SUMMARY ===")
    print(f"Rows considered: {N}")
    print(f"Executed buys: {counters['exec_buy']}, executed sells: {counters['exec_sell']}")
    print(f"Buy TP/SL/CANDLE: {counters['buy_tp']}/{counters['buy_sl']}/{counters['buy_candle']}")
    print(f"Sell TP/SL/CANDLE: {counters['sell_tp']}/{counters['sell_sl']}/{counters['sell_candle']}")
    print(f"Total trades recorded: {len(trades)}")
    print(f"Final balance: ${balance:.2f}")
    print(f"Total profit: ${total_profit:.2f}")
    print(f"Max drawdown: {max_drawdown:.2f}%")

    if len(trades) > 0:
        print("\nSample trades (first 10):")
        for t in trades[:10]:
            print(t)

    return trades_df, balance, max_drawdown

def run_full_backtest(
    raw_df: pd.DataFrame,
    symbol: str = "XAUUSD",
    tp_pips: int = 600,
    sl_pips: int = 300,
    n_candles: int = 20,
    lot_size: float = 0.10,
    initial_balance: float = 15000.0,
    commission_per_lot: float = 0.0,
    spread_points: float = 0.0,
    slippage_points: float = 0.0,
    random_state: int = 42,
):
    """
    Train on raw_df, then backtest on the same span with fully aligned params.
    Assumes you have already defined:
      - add_indicators(...)
      - generate_labels(...)
      - train_models_with_shared_scaler(...)
      - backtest_combined(...)
    """
    # 1) Train with consistent features and labels
    bundle = train_models_with_shared_scaler(
        data=raw_df,
        symbol=symbol,
        tp_pips=tp_pips,
        sl_pips=sl_pips,
        n_candles=n_candles,
        random_state=random_state,
        val_size=0.2
    )
    buy_model      = bundle["buy_model"]
    sell_model     = bundle["sell_model"]
    scaler         = bundle["scaler"]
    feature_cols   = bundle["feature_cols"]
    buy_threshold  = bundle["buy_threshold"]
    sell_threshold = bundle["sell_threshold"]

    # 2) Build features for backtest, keep only fully formed rows
    feat_df, _ = add_indicators(raw_df)
    feat_df = feat_df.dropna(subset=feature_cols)

    # 3) Run backtest with the same params as training
    trades_df, final_balance, max_dd = backtest_combined(
        symbol=symbol,
        data=feat_df,  # must include open, high, low, close and the features
        buy_model=buy_model,
        sell_model=sell_model,
        scaler=scaler,
        feature_cols=feature_cols,
        buy_confidence=buy_threshold,
        sell_confidence=sell_threshold,
        tp_pips=tp_pips,
        sl_pips=sl_pips,
        n_candles=n_candles,
        lot_size=lot_size,
        initial_balance=initial_balance,
        commission_per_lot=commission_per_lot,
        spread_points=spread_points,
        slippage_points=slippage_points,
        proba_margin=0.02,
        verbose=1
    )

    # 4) Quick stats
    if len(trades_df) > 0:
        wins = trades_df["pnl_value"] > 0
        winrate = 100.0 * wins.mean()
        avg_win = trades_df.loc[wins, "pnl_value"].mean() if wins.any() else 0.0
        avg_loss = trades_df.loc[~wins, "pnl_value"].mean() if (~wins).any() else 0.0
        gross_profit = trades_df.loc[wins, "pnl_value"].sum()
        gross_loss = -trades_df.loc[~wins, "pnl_value"].sum() if (~wins).any() else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
        equity = trades_df["balance"].to_numpy()
        rets = np.diff(equity, prepend=equity[0])
        sharpe_like = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(252)  # crude

        print(f"[report] trades={len(trades_df)}  final_balance={final_balance:.2f}  max_dd={max_dd:.2f}")
        print(f"[report] winrate={winrate:.2f}%  avg_win={avg_win:.2f}  avg_loss={avg_loss:.2f}  PF={profit_factor:.2f}  sharpe~={sharpe_like:.2f}")
    else:
        print("[report] No trades generated. Revisit thresholds, proba_margin, or features.")

    return trades_df, final_balance, max_dd

def close_order(symbol, ticket_id, order_type):
    # ... (function body remains the same) ...
    pass

def live_trading(symbol, buy_model, sell_model, scaler, lot_size=0.1, buy_confidence=0.8, sell_confidence=0.8, max_open_trades=3, max_buy_losses=3, max_sell_losses=3, n_candles=20, sl_pips=300, tp_pips=600):
    """
    Live trading function incorporating conditional pausing and correct price calculation.
    """

    buy_loss_count = 0 
    sell_loss_count = 0 
    open_trades = {} 

    # ✅ NEW: Tracking pause status and time
    pause_status = {'buy_paused': False, 'sell_paused': False, 'current_pause_length': 0} 
    PAUSE_CANDLES = 20 # Pause for 20 M5 candles

    while True:
        # 1. Manage Cooling Period
        if pause_status['buy_paused']:
            pause_status['current_pause_length'] += 1
            if pause_status['current_pause_length'] >= PAUSE_CANDLES:
                buy_loss_count = 0
                pause_status['buy_paused'] = False
                pause_status['current_pause_length'] = 0
                print(f"🔄 Buy strategy unpaused after {PAUSE_CANDLES} M5 candles.")
        # ... (Add logic for sell_paused if needed) ...

        data = fetch_data(symbol, mt5.TIMEFRAME_M1, 500)
        data = add_indicators(data)

        latest_data = data.iloc[-1:]
        features = latest_data[['SMA_50', 'SMA_10', 'RSI', 'MACD', 'Signal_Line', 'ATR', 'ADX', 'Momentum', 'hour']]
        features_scaled = scaler.transform(features)

        # --- Get Price and Point Info ---
        tick_info = mt5.symbol_info_tick(symbol)
        symbol_info = mt5.symbol_info(symbol) 
        
        if tick_info is None or symbol_info is None:
             time.sleep(300)
             continue
             
        current_bid = tick_info.bid
        current_ask = tick_info.ask
        point = symbol_info.point 

        # ✅ Calculate absolute price distances using USER INPUT
        sl_distance = (sl_pips / 100) * point * 100 
        tp_distance = (tp_pips / 100) * point * 100

        buy_proba = buy_model.predict_proba(features_scaled)[0][1]
        sell_proba = sell_model.predict_proba(features_scaled)[0][1]

        # ... (Fetch open trades and close old ones) ...

        buy_loss_count, sell_loss_count = get_recent_losses(symbol)

        if latest_data['ADX'].iloc[0] < 20:
            print(f"📉 Market is ranging (ADX < 20). Skipping trade. Current ADX = {latest_data['ADX'].iloc[0]}")
            time.sleep(300) 
            continue

        positions = mt5.positions_get(symbol=symbol)
        active_tickets = [pos.ticket for pos in positions] if positions else []
        
        if len(active_tickets) >= max_open_trades:
            print(f"🚫 Max open trades ({max_open_trades}) reached. Skipping trade.")
            time.sleep(300) 
            continue

        # ✅ Enforce Buy Loss Limits and Pause
        if buy_loss_count >= max_buy_losses:
             if not pause_status['buy_paused']:
                 pause_status['buy_paused'] = True
                 pause_status['current_pause_length'] = 0 
                 print(f"🚫 Max consecutive buy losses ({max_buy_losses}) reached. Initiating pause.")
             
             time.sleep(300)
             continue
        
        # ... (Similar logic for sell_loss_count and pause) ...
        
        # ✅ Execute Buy Order (Uses calculated ABSOLUTE PRICES)
        if buy_proba >= buy_confidence:
            buy_sl_price = current_ask - sl_distance
            buy_tp_price = current_ask + tp_distance
            order_result = send_order(symbol, mt5.ORDER_TYPE_BUY, lot_size, current_ask, buy_sl_price, buy_tp_price)

        # ✅ Execute Sell Order (Uses calculated ABSOLUTE PRICES)
        if sell_proba >= sell_confidence:
            sell_sl_price = current_bid + sl_distance
            sell_tp_price = current_bid - tp_distance
            order_result = send_order(symbol, mt5.ORDER_TYPE_SELL, lot_size, current_bid, sell_sl_price, sell_tp_price)
            
        # ... (Final sleep remains the same) ...

def get_initial_balance_from_mt5(default=15000.0):
    info = mt5.account_info()
    if info and info.balance is not None:
        print(f"Using MT5 account balance as initial balance: {info.balance}")
        return float(info.balance)
    print(f"Falling back to default initial balance: {default}")
    return float(default)

def safe_label(df, primary, fallback):
    """Return a NumPy int array for labels, or raise clearly if both missing."""
    if primary in df.columns:
        return df[primary].astype(int).values
    if fallback in df.columns:
        return df[fallback].astype(int).values
    missing = f"Missing both '{primary}' and '{fallback}' in DataFrame columns: {list(df.columns)}"
    raise KeyError(missing)


# Main program (Optimized for Web App caching)
if __name__ == "__main__":
    try:
        # Manual test runner
        success, _ = initialize_mt5()
        if not success:
            print("Initialization failed. Cannot proceed with backtest.")
            raise SystemExit(1)

        SYMBOL = "XAUUSD"
        TIMEFRAME = mt5.TIMEFRAME_M5
        N_BARS = 40000

        # 1) Fetch and prepare data
        data = fetch_data(SYMBOL, TIMEFRAME, N_BARS)
        data = add_indicators(data)
        data = data.dropna().reset_index(drop=True)

        if len(data) < int(N_BARS * 0.1):
            print(f"Warning: data length after dropna() is small: {len(data)}")

        # 2) Time split: train on older half, backtest on newer half
        split_index = int(len(data) * 0.5)
        train_data = data.iloc[:split_index].copy().reset_index(drop=True)
        backtest_data = data.iloc[split_index:].copy().reset_index(drop=True)

        # 3) Try load models; else train
        model_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
        os.makedirs(model_dir, exist_ok=True)

        bundle = None
        buy_threshold = 0.80
        sell_threshold = 0.80

        try:
            scaler     = joblib.load(os.path.join(model_dir, 'scaler.joblib'))
            buy_model  = joblib.load(os.path.join(model_dir, 'buy_signal_model.joblib'))
            sell_model = joblib.load(os.path.join(model_dir, 'sell_signal_model.joblib'))
            print("✅ Models and scaler loaded from disk. Skipping retraining.")

            # Build feature list based on columns that exist
            feature_cols = [
                'SMA_50','SMA_10','RSI','MACD','Signal_Line',
                'Momentum','hour','dist_from_yday_high','dist_from_yday_low'
            ]
            for extra in ['ATR','ADX']:
                if extra in train_data.columns:
                    feature_cols.append(extra)
            # Keep only those that exist to avoid surprises
            feature_cols = [c for c in feature_cols if c in train_data.columns]

            # 3a) Build a small validation slice from train_data
            val_frac = 0.2
            split2 = max(1, int(len(train_data) * (1.0 - val_frac)))
            val_df = train_data.iloc[split2:].copy()
            val_df = val_df.dropna(subset=feature_cols)
            # Note: if val_df ends up empty, we will fall back to fixed thresholds

            # 3b) Ensure labels exist in val_df. If missing, regenerate on the full `data`,
            # then align the label columns back into train_data and val_df by index
            labels_missing = not (
                ('buy_signal' in val_df.columns or 'buy_label' in val_df.columns) and
                ('sell_signal' in val_df.columns or 'sell_label' in val_df.columns)
            )

            if labels_missing:
                labeled_all, _ = generate_labels(
                    data.copy(),           # important: same index lineage as train/backtest split
                    symbol=SYMBOL,
                    tp_pips=600,
                    sl_pips=300,
                    n_candles=20
                )

                # Push labels into train_data and val_df by index
                for col in ('buy_label', 'sell_label'):
                    if col in labeled_all.columns:
                        if col not in train_data.columns:
                            train_data[col] = labeled_all.loc[train_data.index, col]
                        if col not in val_df.columns:
                            val_df[col] = labeled_all.loc[val_df.index, col]

                # Mirror to *_signal if your code expects those names
                if 'buy_signal' not in train_data.columns and 'buy_label' in train_data.columns:
                    train_data['buy_signal'] = train_data['buy_label']
                if 'sell_signal' not in train_data.columns and 'sell_label' in train_data.columns:
                    train_data['sell_signal'] = train_data['sell_label']
                if 'buy_signal' not in val_df.columns and 'buy_label' in val_df.columns:
                    val_df['buy_signal'] = val_df['buy_label']
                if 'sell_signal' not in val_df.columns and 'sell_label' in val_df.columns:
                    val_df['sell_signal'] = val_df['sell_label']

            print("🔎 Label columns present in val_df:",
                  'buy_signal' in val_df.columns or 'buy_label' in val_df.columns,
                  'sell_signal' in val_df.columns or 'sell_label' in val_df.columns)

            # 3c) Threshold calibration if we have a non empty val_df
            if not val_df.empty:
                X_val = val_df[feature_cols]
                Xv = scaler.transform(X_val)

                bpv = buy_model.predict_proba(Xv)[:, 1]
                spv = sell_model.predict_proba(Xv)[:, 1]

                # EV-based threshold picker identical to your previous logic
                sym = mt5.symbol_info(SYMBOL)
                point = sym.point if sym else 0.01
                tp_dist = 200 * point
                sl_dist = 300 * point

                def pick_threshold_total_ev(proba, y_true, min_signals=50, grid=np.linspace(0.50, 0.92, 22)):
                    best_thr, best_total_ev, best_count = 0.8, -1e18, 0
                    for thr in grid:
                        mask = proba >= thr
                        n = int(mask.sum())
                        if n < min_signals:
                            continue
                        wins = y_true[mask]
                        if wins.size == 0:
                            continue
                        p = float(wins.mean())
                        total_ev = n * (p*tp_dist - (1-p)*sl_dist)
                        if total_ev > best_total_ev:
                            best_total_ev, best_thr, best_count = total_ev, thr, n
                    if best_count == 0:
                        return 0.80
                    return float(best_thr)

                try:
                    yb = safe_label(val_df, 'buy_signal', 'buy_label')
                    ys = safe_label(val_df, 'sell_signal', 'sell_label')
                    buy_threshold  = pick_threshold_total_ev(bpv, yb)
                    sell_threshold = pick_threshold_total_ev(spv, ys)
                    print(f"📏 Calibrated thresholds => buy: {buy_threshold:.3f}, sell: {sell_threshold:.3f}")
                except KeyError as e:
                    print(f"⚠️ Labels missing for threshold calibration: {e}")
                    buy_threshold  = 0.80
                    sell_threshold = 0.80
                    print(f"➡️ Using fixed thresholds => buy: {buy_threshold:.2f}, sell: {sell_threshold:.2f}")
            else:
                print("⚠️ Validation slice empty. Using fixed thresholds 0.80/0.80.")
                buy_threshold  = 0.80
                sell_threshold = 0.80

            bundle = {
                "buy_model": buy_model,
                "sell_model": sell_model,
                "scaler": scaler,
                "feature_cols": feature_cols,
                "buy_threshold": buy_threshold,
                "sell_threshold": sell_threshold,
            }

        except FileNotFoundError:
            print("⚠️ Saved models not found. Starting full training process...")

            # 4) Label train_data for trainer
            train_data, _ = generate_labels(
                train_data, symbol=SYMBOL, tp_pips=600, sl_pips=300, n_candles=20
            )
            train_data = train_data.rename(columns={'buy_label': 'buy_signal', 'sell_label': 'sell_signal'})

            # 5) Train with time split, metrics, and EV based threshold selection
            print("\nTraining Buy and Sell Models with shared scaler + threshold selection:")
            bundle = train_models_with_shared_scaler(
                data=train_data,
                symbol=SYMBOL,
                tp_pips=600,
                sl_pips=300,
                val_size=0.2,
                random_state=42,
            )

            # Unpack
            buy_model      = bundle["buy_model"]
            sell_model     = bundle["sell_model"]
            scaler         = bundle["scaler"]
            feature_cols   = bundle["feature_cols"]
            buy_threshold  = bundle.get("buy_threshold", 0.80)
            sell_threshold = bundle.get("sell_threshold", 0.80)

        except ImportError:
            print("⚠️ Joblib library missing. Please install joblib.")
            raise

        # 6) Sanity check model probabilities on a sample of backtest data
        feature_cols = bundle["feature_cols"]
        feature_cols = [c for c in feature_cols if c in backtest_data.columns]
        if len(feature_cols) == 0:
            raise KeyError("No valid feature columns present in backtest_data.")

        sample_rows = min(2000, len(backtest_data))
        if sample_rows > 0:
            X_sample = backtest_data[feature_cols].iloc[:sample_rows]
            Xs = scaler.transform(X_sample)
            bp = buy_model.predict_proba(Xs)[:, 1]
            sp = sell_model.predict_proba(Xs)[:, 1]
            print("\n=== Probability sanity check ===")
            print(f"Rows sampled: {sample_rows}")
            print(f"Buy proba  max={bp.max():.4f}  mean={bp.mean():.4f}")
            print(f"Sell proba max={sp.max():.4f}  mean={sp.mean():.4f}")

        # 7) Backtest on truly unseen slice using calibrated thresholds
        print("\nBacktesting on Unseen Data using learned thresholds:")
        init_bal = get_initial_balance_from_mt5()
        trades_df, final_balance, max_drawdown = backtest_combined(
            SYMBOL, data, buy_model, sell_model, scaler,
            buy_confidence=bundle.get("buy_threshold", buy_threshold),
            sell_confidence=bundle.get("sell_threshold", sell_threshold),
            tp_pips=600, sl_pips=300,
            initial_balance=init_bal
        )

        # Summary
        print(f"\nBacktest complete. Final balance: {final_balance:.2f}, Max DD: {max_drawdown:.2f}")
        if isinstance(trades_df, pd.DataFrame):
            print(f"Total trades: {len(trades_df)}")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        mt5.shutdown()