import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import warnings
import matplotlib.pyplot as plt
import os

from env_loader import load_env, mt5_login_if_configured

warnings.filterwarnings("ignore")
load_env()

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

def fetch_data(symbol, timeframe, count=2000):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        fallback_symbol = symbol.replace(".cash", "")
        rates = mt5.copy_rates_from_pos(fallback_symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            return None
        symbol = fallback_symbol
        
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['range'] = (df['high'] - df['low']) / df['close']
    df['momentum'] = df['close'] - df['close'].shift(4) # 4 weeks = 1 month
    df.dropna(inplace=True)
    return df

def train_and_plot_hmm(df, symbol):
    # Split Data
    split_idx = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    features = ['log_return', 'range', 'momentum']
    X_train_raw = train_df[features].values
    X_test_raw = test_df[features].values
    X_full_raw = df[features].values
    
    # Scale features so momentum (scale of 100) doesn't dominate log return (scale of 0.001)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_full = scaler.transform(X_full_raw)
    
    model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(X_train)
    
    # State 0 mean corresponds to the scaled log return
    return_means = model.means_[:, 0]
    bullish_state = np.argmax(return_means)
    bearish_state = np.argmin(return_means)
    chop_state = [i for i in range(3) if i != bullish_state and i != bearish_state][0]
    
    # Predict on entire dataset
    full_states = model.predict(X_full)
    df['predicted_state'] = full_states
    
    conditions = [
        df['predicted_state'] == bullish_state,
        df['predicted_state'] == bearish_state,
        df['predicted_state'] == chop_state
    ]
    choices = ['BULLISH', 'BEARISH', 'CHOP']
    df['regime'] = np.select(conditions, choices, default='CHOP')
    
    # Plotting
    plt.figure(figsize=(16, 8))
    plt.plot(df.index, df['close'], color='black', linewidth=1.5, label='Price')
    
    # Shade regimes
    for regime, color in zip(['BULLISH', 'BEARISH', 'CHOP'], ['green', 'red', 'yellow']):
        mask = df['regime'] == regime
        plt.fill_between(df.index, df['close'].min(), df['close'].max(), where=mask, color=color, alpha=0.3, label=f'{regime} Regime')
    
    # Draw vertical line for Train/Test split
    split_date = df.index[split_idx]
    plt.axvline(x=split_date, color='blue', linestyle='--', linewidth=3, label='Train / OOS Split')
    
    # Deduplicate legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper left')
    
    plt.title(f"{symbol} 1W Timeframe - HMM Regimes (Train vs Out-Of-Sample)", fontsize=16)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Close Price", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Save Image
    save_path = os.path.join(os.getcwd(), f"{symbol.replace('.cash', '')}_1W_Regimes.png")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Saved image: {save_path}")

def main():
    if not initialize_mt5():
        return
        
    for asset in ASSETS:
        df_1w = fetch_data(asset, mt5.TIMEFRAME_W1, count=2000)
        if df_1w is not None:
            train_and_plot_hmm(df_1w, asset)
            
    mt5.shutdown()

if __name__ == "__main__":
    main()
