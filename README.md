# Markov Analysis — HMM Market Regime Forecaster

Hidden Markov Model (HMM) scripts that pull **US30** and **US500** price data from MetaTrader 5, detect **BULLISH / BEARISH / CHOP** regimes, and either backtest on out-of-sample data or plot weekly regime charts.

Built with **hmmlearn**, **pandas**, and the **MetaTrader5** Python API.

## What it does

| Script | Purpose |
|--------|---------|
| `hmm_forecaster.py` | 1H train/test split + OOS accuracy stats; live 1D/1W regime forecast |
| `hmm_forecaster_1w.py` | Weekly regime chart (PNG) with train vs out-of-sample split line |

Both scripts:

1. Connect to MT5 and download OHLC bars.
2. Build features: log return, bar range (volatility proxy), momentum.
3. Fit a **3-state Gaussian HMM** on the training slice (70% of history).
4. Label states by mean return: highest → BULLISH, lowest → BEARISH, middle → CHOP.
5. Predict the hidden state for each bar.

## How it works

```text
MT5 OHLC bars
    → feature engineering (return, range, momentum)
    → GaussianHMM.fit() on training data  [Baum-Welch / EM]
    → model.predict() assigns each bar a hidden state
    → states labeled BULLISH / BEARISH / CHOP by mean log_return
```

```mermaid
flowchart LR
    A[MT5 Terminal] --> B[fetch_data]
    B --> C[Features per bar]
    C --> D[Train 70%]
    D --> E[GaussianHMM 3 states]
    E --> F[predict on test or full series]
    F --> G[Label by mean return]
    G --> H[Stats or regime PNG]
```

### Features (3 per bar)

| Feature | Formula | Captures |
|---------|---------|----------|
| `log_return` | `log(close / close.shift(1))` | Direction / drift |
| `range` | `(high - low) / close` | Volatility |
| `momentum` | `close - close.shift(N)` | Trend (N=10 on 1H, N=4 on 1W) |

`hmm_forecaster_1w.py` also **StandardScaler**-normalizes features so momentum (large numbers) does not dominate log returns (tiny numbers).

### HMM parameters

```python
GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
```

| Parameter | Meaning |
|-------------|---------|
| `n_components=3` | Three hidden regimes (bull / bear / chop) |
| `covariance_type="diag"` | Separate variance per feature, no cross-correlations |
| `n_iter=1000` | Max EM training iterations |
| `random_state=42` | Reproducible fits |

State IDs (0, 1, 2) are arbitrary until labeled. This project sorts by **mean log return** of each state after training.

## Requirements

- **Python 3.12** (MetaTrader5 package does not work reliably on 3.13)
- **MetaTrader 5** installed, running, and logged in
- Broker symbols `US30.cash` / `US500.cash` (falls back to `US30` / `US500` if needed)

## Setup

```powershell
cd Markov_Analysis
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open MT5 and log in, then run:

```powershell
py -3.12 hmm_forecaster.py      # backtest + live forecast
py -3.12 hmm_forecaster_1w.py   # weekly regime PNG charts
```

Generated PNGs are saved in this folder but are **gitignored** (regenerate anytime).

## Credentials (safe by default)

**No passwords are in the code.** MT5 login is optional.

| Mode | What you do |
|------|-------------|
| **Default (recommended)** | Log into MT5 manually. No `.env` file needed. |
| **Optional auto-login** | Copy `.env.example` → `.env` and fill in values locally only. |

`.env` is in `.gitignore` and will **never** be committed if you follow normal git workflow.

```powershell
# Before every first commit — sanity check (should print nothing sensitive):
git status          # .env must NOT appear
git grep -i password
```

**Never commit:** `.env`, real account numbers, API keys, or files named `*credentials*` / `*secrets*`.

## Project structure

| File | Role |
|------|------|
| `hmm_forecaster.py` | 1H OOS evaluation + 1D/1W live regime printout |
| `hmm_forecaster_1w.py` | Weekly chart with colored regime shading |
| `env_loader.py` | Loads optional `.env`; MT5 login only if configured |
| `.env.example` | Template (safe to commit — no real values) |
| `.gitignore` | Blocks `.env`, outputs, caches |
| `requirements.txt` | Python dependencies |

## Configuration

Edit the top of either script:

```python
ASSETS = ["US30.cash", "US500.cash"]
TRAIN_RATIO = 0.70   # 70% train, 30% out-of-sample test
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `No module named 'MetaTrader5'` | Use `py -3.12`, not plain `python` (3.13 breaks MT5) |
| MT5 initialize fails | Open MT5 terminal first |
| No data for symbol | Check symbol name in Market Watch |
| Convergence warnings | Normal on some runs; model still produces output |

## Disclaimer

Research / educational tooling — not financial advice. Past regime separation on historical data does not guarantee future performance.
