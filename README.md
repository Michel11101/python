# 🤖 Crypto Paper Trading Bot

A desktop paper trading bot for BTC, ETH, and SOL with a dual-layer machine learning engine (XGBoost + River online learning) and a live run leaderboard that trends upward as the ML improves over successive backtest runs.

Built with **Python + PyQt6** and live Binance market data.

---

## ✨ Features

- **Live paper trading** — BTC/ETH/SOL on Binance, no real money
- **Dual ML engine** — XGBoost batch model + River online learning per asset
- **Ghost trade tracking** — ML-filtered trades are still simulated in the background so the model learns from *every* signal, not just accepted ones
- **Run Leaderboard** — Tracks every backtest run with a live chart that should trend upward as the ML learns
- **5-month backtesting** — Paginated data fetch for ~150 days of history
- **Mega Backtest** — All assets × all timeframes × all modes in one click
- **Hyperparameter rotation** — 6 XGBoost configs rotate across runs to prevent local-optimum lock-in
- **Calibrated thresholds** — Per-run percentile calibration ensures signals always pass through
- **Real-time charts** — Candlesticks, equity curves, trade markers

---

## 📸 Screenshots

> Run the bot, backtest several times, and watch the leaderboard trend upward as the ML learns which signals actually work.

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install PyQt6 pyqtgraph xgboost scikit-learn river pandas numpy requests
```

### 2. Fresh start (required on first run or after any update)

```bash
python reset_fresh.py
```

This wipes stale ML model files and clears the leaderboard history. **Always run this after pulling major updates** — old `.pkl` files trained on a different feature layout will cause silent data scrambling.

### 3. Run the bot

```bash
python main.py
```

---

## 🧠 How the ML Works

The bot uses a two-stage ML pipeline per asset:

### Stage 1 — XGBoost (batch, injected from backtest)
- Trained during each backtest run on all signals seen (real + ghost)
- At the end of the run, the trained model is **injected directly** into the live ML — no win-rate gates
- Each run uses a different hyperparameter config and random seed so the model genuinely explores new architectures

### Stage 2 — River (online, incremental)
- Updates after every single trade outcome in real-time
- Handles market regime shifts that XGBoost can't adapt to mid-session
- Combined with XGBoost via weighted ensemble (XGBoost weight grows as more data accumulates)

### Ghost Trade Tracking
When the ML filters a signal and blocks a trade, the backtester still simulates the trade in the background as a "ghost." The outcome is added to the training history so the model learns **whether it was right to filter it**. This prevents the starvation loop where a cautious model sees fewer trades → less training data → stays cautious forever.

### Inter-Run Improvement Loop
```
Run N backtest
  → Model trained on 5 months of signals (real + ghost)
  → Injected into live MLModel
Run N+1 backtest
  → Loads Run N's model as pretrained
  → Different HP variant (#N mod 6) + different calibration percentile
  → Filters differently → different trade selection → different training data
  → Genuinely better model emerges
```

### Hyperparameter Rotation
Each run uses a different XGBoost config so the model doesn't get stuck in the same local optimum:

| Variant | Estimators | Depth | LR |
|---------|-----------|-------|----|
| 0 | 200 | 5 | 0.05 |
| 1 | 150 | 4 | 0.08 |
| 2 | 300 | 3 | 0.03 |
| 3 | 200 | 6 | 0.04 |
| 4 | 100 | 4 | 0.12 |
| 5 | 250 | 5 | 0.06 |

---

## 📁 File Structure

```
├── main.py                # Entry point
├── main_window.py         # Main PyQt6 application window
│
├── backtester.py          # Backtest engine + _BacktestML (in-run ML)
├── backtest_widget.py     # Backtest UI, leaderboard panel, model injection
│
├── ml_model.py            # Live ML: XGBoost + River per-asset models
├── signals.py             # Technical indicator signals (42 FEATURE_COLS)
├── data_fetcher.py        # Binance API data fetching (3mo / 5mo paginated)
│
├── trader.py              # Live paper trading engine
├── chart_widget.py        # Candlestick + indicator charts
├── stats_widget.py        # Live trading stats display
│
├── config.py              # Assets, colors, ML config, logging helpers
├── database.py            # SQLite trade history
├── leaderboard.py         # Run history persistence (data/run_history.json)
│
├── reset_fresh.py         # Wipe stale models/logs for fresh start
│
├── data/
│   ├── models/            # XGBoost + River pkl files (auto-created)
│   ├── run_history.json   # Leaderboard run history
│   └── trading_bot.db     # SQLite live trade database
│
└── logs/                  # Trade, ML, and backtest logs (auto-created)
```

---

## 🎮 Usage Guide

### Backtesting

1. Select **Asset**, **Timeframe**, and **Mode** (fast/balanced)
2. Click **▶ Run 5-Month** — fetches 150 days of data and runs the backtest
3. After the run, the trained model is automatically injected into the live ML
4. Click **Run 5-Month** again — the ML will filter signals differently this time
5. Watch the **Run Leaderboard** chart trend upward as the ML improves

**Fast mode** — low entry bar, zero cooldown, generates many small trades for quicker ML training
**Balanced mode** — quality entries, moderate frequency, better for longer timeframes

### Mega Backtest

Click **🚀 RUN ALL (5mo)** to test every combination of:
- 3 assets × 9 timeframes × 2 modes = 54 combinations

The best model per asset is injected into live ML at the end.

### Live Trading

Switch to the **Live** tab to start paper trading with real Binance prices. The ML filters signals in real-time using the models trained during backtesting.

---

## 🔧 Modes

| Mode | Risk | Cooldown | Entry Bar | Best For |
|------|------|----------|-----------|---------|
| `fast` | 0.8% | 0 bars | Low (score ≥ 2) | 1m–5m, quick ML training |
| `balanced` | 2% | 2 bars | High (score ≥ 4) | 1h–4h, quality entries |

---

## 📊 Signal Scoring

Each candle is scored across multiple technical indicators. A signal fires when the score meets the mode's minimum:

- EMA cross
- MACD histogram
- RSI divergence
- Stochastic crossover
- ADX + DI spread (trend strength)
- Volume ratio
- Bollinger Band squeeze
- ATR-based momentum

The 42 base features plus 6 engineered interaction features are fed to XGBoost.

---

## 🐛 Known Bugs Fixed

### Critical: Feature Mismatch (v18 → v19)
**What it did:** `backtester.py` built 48-column feature rows using 42 base cols + 6 engineered interactions. `ml_model.py` built 48 columns using 42 base + 2 phantom columns (`tf_agreement`, `tf_buy_votes` that don't exist in signals) + 4 different interactions. The arrays were the same *length* so sklearn never crashed — but every column after position 42 was **scrambled**. The model was trained on one feature layout but predicted on a completely different one, producing garbage predictions.

**Fix:** `ml_model.py` now uses the exact same `_make_row()` function as `backtester.py`.

### Critical: Model Overwrite Loop (v18 → v19)
**What it did:** After each backtest run, `_inject_model()` correctly saved the freshly-trained XGBoost model. Then `warmup_from_backtest()` immediately trained a *new* XGBoost on the same data (with scrambled features) and overwrote it.

**Fix:** `warmup_from_backtest()` now only updates the River online model. XGBoost is handled exclusively by `_inject_model()`.

### Critical: Starvation Loop (v18 → v19)
**What it did:** Because Run 2 used the scrambled model, it predicted garbage and the `_max_consecutive_filter` safety valve let only 1 in 25 trades through. With so few trades, `_BacktestML.train()` was never called (needs ≥ 12 samples). Run 2 returned the same broken model. Runs 3, 4, 5... all identical.

**Fix:** Ghost trade tracking ensures the ML training history includes *all* signals (real + filtered), so there are always enough samples to retrain.

### HP/PCT Rotation Not Working Across Runs
**What it did:** `_BacktestML._retrain_count` reset to 0 at the start of every run. Both HP variant index and calibration percentile are indexed by `_retrain_count`, so every run used HP[0] (depth=5, lr=0.05) and the 30th percentile — producing identical model architectures and identical filtering.

**Fix:** A `retrain_count_offset` (based on leaderboard run number) is passed into `_BacktestML` so each run genuinely advances the HP and calibration rotation.

---

## ⚙️ Configuration

Edit `config.py` to change:

```python
ASSETS       = ["BTCUSDT", "SOLUSDT", "ETHUSDT"]   # Add more assets
STARTING_BALANCE = 1000.0                           # Paper trading balance

ML_CFG = {
    "fast":     {"bootstrap": 10, "min_conf": 0.45},  # XGBoost activates after 10 trades
    "balanced": {"bootstrap": 15, "min_conf": 0.50},
}
```

---

## 🔄 Resetting

If the ML seems stuck or you've pulled a major update:

```bash
python reset_fresh.py
```

This:
- Deletes all `.pkl` model files in `data/models/`
- Clears `data/run_history.json` (leaderboard resets to RUN 1)
- Deletes all log files
- Clears `__pycache__`
- Preserves `trading_bot.db` (live trade history kept)

---

## 📦 Requirements

```
Python >= 3.10
PyQt6
pyqtgraph
xgboost
scikit-learn
river
pandas
numpy
requests
```

Install all at once:
```bash
pip install PyQt6 pyqtgraph xgboost scikit-learn river pandas numpy requests
```

---

## 📝 License

MIT — free to use, fork, and modify.

---

## ⚠️ Disclaimer

This is a **paper trading** bot for educational/research purposes only. It uses simulated money and does not execute real trades. Past backtest performance does not guarantee future results. Do not use this for real financial decisions.
