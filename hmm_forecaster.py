import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from datetime import datetime, timedelta
import warnings

from env_loader import load_env, mt5_login_if_configured

warnings.filterwarnings("ignore")
load_env()

# --- Configuration ---
ASSETS = ["US30.cash", "US500.cash"]
TRAIN_RATIO = 0.70

def initialize_mt5():
    if not mt5.initialize():
        print("[FAIL] Failed to initialize MT5")
        return False
    if not mt5_login_if_configured():
        return False
    print("[OK] Successfully connected to MT5 Terminal")
    return True

def fetch_data(symbol, timeframe, count=5000):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        # Fallback to without .cash if it fails
        fallback_symbol = symbol.replace(".cash", "")
        rates = mt5.copy_rates_from_pos(fallback_symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            return None
        symbol = fallback_symbol
        
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    
    # Calculate Log Returns (Primary feature for Bullish/Bearish states)
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Calculate Volatility (Secondary feature)
    df['range'] = (df['high'] - df['low']) / df['close']
    
    # Calculate Momentum (Third feature)
    df['momentum'] = df['close'] - df['close'].shift(10)
    
    df.dropna(inplace=True)
    return df

def train_and_test_hmm(df, symbol, timeframe_name):
    # Split Data
    split_idx = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    # Features: We use Returns, Volatility, and Momentum to create a 3D matrix
    features = ['log_return', 'range', 'momentum']
    X_train = train_df[features].values
    X_test = test_df[features].values
    
    # Train HMM with 3 States (Bullish, Bearish, Chop)
    model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(X_train)
    
    # Identify states by sorting the mean log_return of each state
    # state_means[:, 0] isolates the mean of the first feature ('log_return')
    return_means = model.means_[:, 0]
    bullish_state = np.argmax(return_means)
    bearish_state = np.argmin(return_means)
    chop_state = [i for i in range(3) if i != bullish_state and i != bearish_state][0]
    
    # Predict on Test Set
    test_states = model.predict(X_test)
    test_df['predicted_state'] = test_states
    
    # Map raw states to text labels
    conditions = [
        test_df['predicted_state'] == bullish_state,
        test_df['predicted_state'] == bearish_state,
        test_df['predicted_state'] == chop_state
    ]
    choices = ['BULLISH', 'BEARISH', 'CHOP']
    test_df['regime'] = np.select(conditions, choices, default='CHOP')
    
    # Calculate Accuracy Metrics on Out-of-Sample Test Set
    bullish_returns = test_df[test_df['regime'] == 'BULLISH']['log_return']
    bearish_returns = test_df[test_df['regime'] == 'BEARISH']['log_return']
    
    bullish_sum = np.exp(bullish_returns.sum()) - 1
    bearish_sum = np.exp(bearish_returns.sum()) - 1
    
    # Calculate bar-by-bar predictive accuracy percentages
    bullish_bars_total = len(bullish_returns)
    bullish_bars_up = len(bullish_returns[bullish_returns > 0])
    bullish_acc = (bullish_bars_up / bullish_bars_total * 100) if bullish_bars_total > 0 else 0
    
    bearish_bars_total = len(bearish_returns)
    bearish_bars_down = len(bearish_returns[bearish_returns < 0])
    bearish_acc = (bearish_bars_down / bearish_bars_total * 100) if bearish_bars_total > 0 else 0
    
    overall_acc = ((bullish_bars_up + bearish_bars_down) / len(test_df)) * 100
    
    print(f"\n==================================================")
    print(f" [INFO] {symbol} | {timeframe_name} TIMEFRAME MODEL")
    print(f"==================================================")
    print(f"Training Bars: {len(train_df)} | Test Bars: {len(test_df)}")
    print(f"Bullish State Mean Return (Train): {return_means[bullish_state]*100:.4f}% per bar")
    print(f"Bearish State Mean Return (Train): {return_means[bearish_state]*100:.4f}% per bar")
    print(f"Chop State Mean Return (Train): {return_means[chop_state]*100:.4f}% per bar")
    print("-" * 50)
    print("Out-of-Sample Performance (Testing Set):")
    print(f"Cumulative Return during predicted BULLISH regimes: {bullish_sum*100:.2f}%")
    print(f"Cumulative Return during predicted BEARISH regimes: {bearish_sum*100:.2f}%")
    print("-" * 50)
    print("Predictive Accuracy (Bar-by-Bar):")
    print(f"Bullish Accuracy (Bars UP when predicting Bullish): {bullish_acc:.1f}%")
    print(f"Bearish Accuracy (Bars DOWN when predicting Bearish): {bearish_acc:.1f}%")
    print(f"Overall Model Accuracy: {overall_acc:.1f}%")
    
    # If the model successfully isolated the positive drift into the Bullish state
    if bullish_sum > bearish_sum:
        print("[SUCCESS] Model successfully separated bullish and bearish environments on OOS data.")
    else:
        print("[WARN] Model struggled to separate regimes cleanly on OOS data.")
        
    return model, bullish_state, bearish_state

def predict_current_regime(symbol, timeframe, timeframe_name, bars=2000):
    df = fetch_data(symbol, timeframe, count=bars)
    if df is None:
        print(f"[ERROR] Could not fetch data for {symbol} on {timeframe_name}")
        return
        
    X = df[['log_return', 'range', 'momentum']].values
    
    # Train full model on all available data for the most accurate current forecast
    model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(X)
    
    return_means = model.means_[:, 0]
    bullish_state = np.argmax(return_means)
    bearish_state = np.argmin(return_means)
    chop_state = [i for i in range(3) if i != bullish_state and i != bearish_state][0]
    
    # Predict the latest state
    hidden_states = model.predict(X)
    current_state = hidden_states[-1]
    
    if current_state == bullish_state:
        regime_name = "BULLISH"
    elif current_state == bearish_state:
        regime_name = "BEARISH"
    else:
        regime_name = "CHOP"
    
    print(f"[{timeframe_name:<2}] {symbol:<10} Current Forecasted Regime: {regime_name}")

def main():
    print("Initiating Markov Analysis Engine...\n")
    if not initialize_mt5():
        return
        
    print("\n" + "="*60)
    print(" PART 1: 1H TIMEFRAME TRAINING & OOS ACCURACY ANALYSIS")
    print("="*60)
    
    for asset in ASSETS:
        df_1h = fetch_data(asset, mt5.TIMEFRAME_H1, count=10000)
        if df_1h is not None:
            train_and_test_hmm(df_1h, asset, "1H")
            
    print("\n" + "="*60)
    print(" PART 2: LIVE MARKET FORECAST (1D and 1W Timeframes)")
    print("="*60)
    
    for asset in ASSETS:
        predict_current_regime(asset, mt5.TIMEFRAME_D1, "1D", bars=2000)
        predict_current_regime(asset, mt5.TIMEFRAME_W1, "1W", bars=1000)
        
    mt5.shutdown()
    print("\n[OK] Analysis Complete. MT5 disconnected.")

if __name__ == "__main__":
    main()
