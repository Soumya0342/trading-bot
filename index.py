#!/usr/bin/env python3
"""
Standalone Script:
Calculates the average candle length (in pips) for GOLD (XAUUSD)
on the last 20,000 candles from MetaTrader 5 (5-minute timeframe).

Requirements:
- MetaTrader5
- pandas, numpy
- livetrading.py must be in the same folder (for initialize_mt5, fetch_data)
"""

import numpy as np
import MetaTrader5 as mt5
from livetrading import initialize_mt5, fetch_data

# ----------------------------
# FIXED SETTINGS
# ----------------------------
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M5
N_BARS = 20000

def resolve_pip_size(symbol: str) -> float:
    """
    Determines pip size automatically based on broker's symbol info.
    For gold:
      - 0.01 = 1 pip (most brokers)
      - 0.001 = 0.01 pip (scale to 0.01)
    """
    info = mt5.symbol_info(symbol)
    if not info or not info.point:
        return 0.01  # default fallback
    point = float(info.point)
    if np.isclose(point, 0.001):
        return 0.01
    elif np.isclose(point, 0.01):
        return 0.01
    elif np.isclose(point, 0.1):
        return 0.1
    else:
        return round(point, 5)

def main():
    # Initialize MT5
    ok, _ = initialize_mt5()
    if not ok:
        print("❌ Failed to initialize MT5 connection.")
        return

    print(f"Fetching {N_BARS} candles for {SYMBOL} (5-minute timeframe)...")
    df = fetch_data(SYMBOL, TIMEFRAME, N_BARS)
    if df is None or df.empty:
        print("❌ No data fetched. Check symbol or MT5 connection.")
        return

    # Determine pip size
    pip_size = resolve_pip_size(SYMBOL)

    # Calculate candle range in pips
    candle_lengths = (df['high'] - df['low']) / pip_size
    avg_length = candle_lengths.mean()
    median_length = candle_lengths.median()
    max_length = candle_lengths.max()
    min_length = candle_lengths.min()

    # Display results
    print("\n📊 Candle Length Analysis (5-Minute Timeframe)")
    print("------------------------------------------------")
    print(f"Symbol: {SYMBOL}")
    print(f"Data Points: {len(df)}")
    print(f"Pip Size: {pip_size}")
    print(f"Average Candle Length: {avg_length:.2f} pips")
    print(f"Median Candle Length:  {median_length:.2f} pips")
    print(f"Maximum Candle Length: {max_length:.2f} pips")
    print(f"Minimum Candle Length: {min_length:.2f} pips")

    mt5.shutdown()

if __name__ == "__main__":
    main()
