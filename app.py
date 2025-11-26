# app.py
from flask import Flask, jsonify, request
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import traceback
import os
import uuid
import MetaTrader5 as mt5

# Dramatiq imports
import dramatiq
from dramatiq.brokers.redis import RedisBroker
from dramatiq.middleware import AgeLimit, TimeLimit, Callbacks

# Import your trading engine functions (same as before)
from livetrading import (
    initialize_mt5, fetch_data, add_indicators, generate_labels,
    train_model, train_models_with_shared_scaler, backtest_combined
)

# -----------------------
# Configure Flask + DB
# -----------------------
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///trading_data.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# -----------------------
# Database models (same as before)
# -----------------------
class BacktestRun(db.Model):
    id = db.Column(db.String(50), primary_key=True)
    symbol = db.Column(db.String(10), nullable=False)
    n_bars = db.Column(db.Integer, nullable=False)
    final_balance = db.Column(db.Float)
    max_drawdown = db.Column(db.Float)
    total_trades = db.Column(db.Integer)
    status = db.Column(db.String(20), default='PENDING')
    start_time = db.Column(db.DateTime)
    end_time = db.Column(db.DateTime)
    buy_threshold = db.Column(db.Float)
    sell_threshold = db.Column(db.Float)
    trades = db.relationship('TradeResult', backref='backtest', lazy='dynamic')

    def to_dict(self):
        final_balance_num = float(self.final_balance) if self.final_balance is not None else None
        max_drawdown_num = float(self.max_drawdown) if self.max_drawdown is not None else None
        final_balance_str = f"{final_balance_num:.2f}" if final_balance_num is not None else None
        max_drawdown_str = f"{max_drawdown_num:.2f}%" if max_drawdown_num is not None else None

        buy_thr_num = float(self.buy_threshold) if self.buy_threshold is not None else None
        sell_thr_num = float(self.sell_threshold) if self.sell_threshold is not None else None
        buy_thr_str = f"{buy_thr_num:.3f}" if buy_thr_num is not None else None
        sell_thr_str = f"{sell_thr_num:.3f}" if sell_thr_num is not None else None

        return {
            'id': self.id,
            'symbol': self.symbol,
            'final_balance': final_balance_num,
            'max_drawdown': max_drawdown_num,
            'total_trades': self.total_trades,
            'status': self.status,
            'start_time': str(self.start_time) if self.start_time else None,
            'end_time': str(self.end_time) if self.end_time else None,
            'final_balance_display': final_balance_str,
            'max_drawdown_display': max_drawdown_str,
            'buy_threshold': buy_thr_num,
            'sell_threshold': sell_thr_num,
            'buy_threshold_display': buy_thr_str,
            'sell_threshold_display': sell_thr_str,
        }

class TradeResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    backtest_id = db.Column(db.String(50), db.ForeignKey('backtest_run.id'), nullable=False)
    trade_type = db.Column(db.String(4))
    entry_price = db.Column(db.Float)
    exit_price = db.Column(db.Float)
    profit = db.Column(db.Float)

# -----------------------
# Configure Dramatiq broker + middleware
# -----------------------
REDIS_URL = "redis://localhost:6379/0"
broker = RedisBroker(url=REDIS_URL)
# register broker as default
dramatiq.set_broker(broker)

# Useful middlewares (optional): you can add or remove as you like
dramatiq.middleware.Middleware = (AgeLimit, TimeLimit, Callbacks)  # no-op here but kept for clarity

# -----------------------
# Background actor (worker will execute this)
# -----------------------
@dramatiq.actor(queue_name="backtests", max_retries=0)
def run_backtest_task(task_id, params):
    """
    Worker actor: runs inside Dramatiq worker process.
    Updates existing BacktestRun DB record instead of inserting duplicate rows.
    """
    try:
        symbol = params.get('symbol', 'XAUUSD')
        n_bars = int(params.get('n_bars', 40000))
        tp_pips = float(params.get('tp_pips', 450))
        sl_pips = float(params.get('sl_pips', 300))
        mt5_account = params.get('mt5_account')
        mt5_password = params.get('mt5_password')
        mt5_server = params.get('mt5_server')

        # 1) Initialize MT5 (inside worker)
        success, local_is_user_login = initialize_mt5(mt5_account, mt5_password, mt5_server)
        if not success:
            raise RuntimeError("Failed to initialize MT5 in worker.")

        # 2) Mark DB record as STARTED (update existing created by endpoint)
        with app.app_context():
            run_record = BacktestRun.query.get(task_id)
            if run_record:
                run_record.status = 'STARTED'
                run_record.start_time = datetime.utcnow()
                db.session.add(run_record)
                db.session.commit()
            else:
                # fallback: create record if missing (rare)
                run_record = BacktestRun(
                    id=task_id,
                    symbol=symbol,
                    n_bars=n_bars,
                    status='STARTED',
                    start_time=datetime.utcnow()
                )
                db.session.add(run_record)
                db.session.commit()

        # 3) Data fetch + prepare
        raw_data = fetch_data(symbol, mt5.TIMEFRAME_M5, n_bars)
        data_with_indicators = add_indicators(raw_data)
        data_with_indicators = data_with_indicators.dropna().reset_index(drop=True)

        # 4) Split and label/train
        split_index = int(len(data_with_indicators) * 0.5)
        train_data = data_with_indicators.iloc[:split_index].copy().reset_index(drop=True)
        backtest_data = data_with_indicators.iloc[split_index:].copy().reset_index(drop=True)

        train_data_labeled, _ = generate_labels(
            train_data,
            symbol=symbol,
            tp_pips=tp_pips,
            sl_pips=sl_pips,
            n_candles=20
        )
        train_data_labeled = train_data_labeled.rename(
            columns={'buy_label': 'buy_signal', 'sell_label': 'sell_signal'}
        )

        # ✅ Use the bundle dict returned by train_models_with_shared_scaler
        bundle = train_models_with_shared_scaler(
            train_data_labeled,
            symbol=symbol,
            tp_pips=tp_pips,
            sl_pips=sl_pips,
        )
        buy_model = bundle["buy_model"]
        sell_model = bundle["sell_model"]
        scaler    = bundle["scaler"]
        buy_thr   = bundle.get("buy_threshold", 0.80)
        sell_thr  = bundle.get("sell_threshold", 0.80)

        # 5) Run backtest with auto calibrated thresholds
        trades_df, balance, drawdown = backtest_combined(
            symbol,
            backtest_data,
            buy_model,
            sell_model,
            scaler,
            buy_confidence=buy_thr,
            sell_confidence=sell_thr,
            tp_pips=tp_pips,
            sl_pips=sl_pips
        )

        # 6) Save results
        with app.app_context():
            run_record = BacktestRun.query.get(task_id)
            if run_record:
                run_record.final_balance = float(balance)
                run_record.max_drawdown = float(drawdown)
                run_record.total_trades = len(trades_df)
                run_record.status = 'SUCCESS'
                run_record.end_time = datetime.utcnow()
                run_record.buy_threshold = float(buy_thr)
                run_record.sell_threshold = float(sell_thr)
                # save trade rows
                for _, row in trades_df.iterrows():
                    tr = TradeResult(
                        backtest_id=task_id,
                        trade_type=row.get('type'),
                        entry_price=row.get('entry_price'),
                        exit_price=row.get('exit_price'),
                        profit=row.get('profit')
                    )
                    db.session.add(tr)
                db.session.commit()

            else:
                # very unlikely — create minimal summary
                new_run = BacktestRun(
                    id=task_id,
                    symbol=symbol,
                    n_bars=n_bars,
                    final_balance=float(balance),
                    max_drawdown=float(drawdown),
                    total_trades=len(trades_df),
                    status='SUCCESS',
                    start_time=None,
                    end_time=datetime.utcnow()
                )
                db.session.add(new_run)
                db.session.commit()

    except Exception as e:
        import traceback as _tb
        _tb.print_exc()
        # Try to mark failure in DB but don't let that hide the original error
        try:
            with app.app_context():
                rec = BacktestRun.query.get(task_id)
                if rec:
                    rec.status = 'FAILURE'
                    rec.end_time = datetime.utcnow()
                    db.session.add(rec)
                    db.session.commit()
        except Exception as db_e:
            print("Failed to update DB on worker exception:", repr(db_e))
        # Re-raise so dramatiq logs exception and (if configured) retries or alerts.
        raise

# -----------------------
# HTTP endpoints (Flask)
# -----------------------
@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/api/backtest', methods=['POST'])
def run_backtest_endpoint():
    data = request.get_json() or {}
    # create task id (unique)
    task_id = str(uuid.uuid4())
    # Send actor to queue, pass minimal args (task_id and params)
    run_backtest_task.send(task_id, data)
    # create DB record with PENDING until worker picks it up (worker marks STARTED itself)
    with app.app_context():
        run = BacktestRun(id=task_id, symbol=data.get('symbol','XAUUSD'), n_bars=int(data.get('n_bars',40000)), status='PENDING')
        db.session.add(run)
        db.session.commit()
    return jsonify({"status":"accepted","task_id":task_id})

@app.route('/api/task_status/<task_id>', methods=['GET'])
def check_task_status(task_id):
    with app.app_context():
        run = BacktestRun.query.get(task_id)
        if not run:
            return jsonify({"status":"error","message":"task not found"}), 404
        return jsonify({"status":"success","summary":run.to_dict()})

@app.route('/api/backtest_results/<task_id>', methods=['GET'])
def get_backtest_results(task_id):
    with app.app_context():
        run = BacktestRun.query.get(task_id)
        if not run:
            return jsonify({"status":"error","message":"task not found"}), 404
        trades = TradeResult.query.filter_by(backtest_id=task_id).all()
        trades_list = [{
            'type': t.trade_type,
            'entry_price': t.entry_price,
            'exit_price': t.exit_price,
            'profit': f"{t.profit:.2f}" if t.profit is not None else None
        } for t in trades]
        return jsonify({"status":"success","summary":run.to_dict(),"trades":trades_list})

# -----------------------
# Create DB tables if run directly
# -----------------------
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    # run Flask app for development
    app.run(host='0.0.0.0', port=5000, debug=True)
