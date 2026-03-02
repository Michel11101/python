# config.py — Combined helpers + trade_logger. Single import for all config, colors, and logging.
import os, json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Core ─────────────────────────────────────────────────────────────────────
ASSETS       = ["BTCUSDT", "SOLUSDT", "ETHUSDT"]
TIMEFRAMES   = ["1m", "3m", "5m", "15m", "1h"]
ALL_TIMEFRAMES    = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "1d"]
BACKTEST_TIMEFRAMES = ALL_TIMEFRAMES
BACKTEST_MODES    = ["fast", "balanced"]
LIVE_MODE         = "fast"
STARTING_BALANCE  = 1000.0
CANDLES_TO_FETCH  = 200

MODE_TIMEFRAMES = {
    "fast":     ["1m", "3m"],
    "balanced": ["5m", "15m"],
}

ML_CFG = {
    # fast: low bootstrap so XGBoost kicks in fast, starts permissive (0.45)
    # threshold self-tightens via _update_threshold as River learns
    "fast":     {"retrain_n": 5,  "retrain_min": 2, "bootstrap": 10, "min_conf": 0.45},
    "balanced": {"retrain_n": 5,  "retrain_min": 5, "bootstrap": 15, "min_conf": 0.50},
}

TRADE_PARAMS = {
    "fast":     {"max_pos": 0.10, "risk": 0.015, "atr_sl": 1.5, "rr": 1.5,
                 "trail": 0.8,  "cooldown": 0, "be_rr": 0.8, "max_open": 3},
    "balanced": {"max_pos": 0.25, "risk": 0.035, "atr_sl": 1.8, "rr": 2.2,
                 "trail": 1.2,  "cooldown": 1, "be_rr": 0.6, "max_open": 1},
}

# ── Paths ────────────────────────────────────────────────────────────────────
DB_PATH    = os.path.join(PROJECT_ROOT, "data", "trading_bot.db")
LOG_DIR    = os.path.join(PROJECT_ROOT, "logs")
MODEL_DIR  = os.path.join(PROJECT_ROOT, "data", "models")

# ── GUI ──────────────────────────────────────────────────────────────────────
APP_TITLE  = "Crypto Paper Trading Bot v18 — Fast/Balanced"
REFRESH_MS = {"fast": 2000, "balanced": 5000}

COLOR_BG      = "#1e1e2e"
COLOR_PANEL   = "#2a2a3e"
COLOR_ACCENT  = "#7c3aed"
COLOR_GREEN   = "#22c55e"
COLOR_RED     = "#ef4444"
COLOR_YELLOW  = "#f59e0b"
COLOR_TEXT    = "#e2e8f0"
COLOR_SUBTEXT = "#94a3b8"
COLOR_ORANGE  = "#f97316"
COLOR_BULL    = COLOR_GREEN
COLOR_BEAR    = COLOR_RED
CHART_CANDLES_DISPLAY = 100

def fmt_usd(v):   return f"{'+' if v>0 else ''}${v:,.2f}"
def fmt_pct(v):   return f"{'+' if v>0 else ''}{v:.2f}%"
def fmt_price(v):
    if v >= 1000: return f"${v:,.2f}"
    return f"${v:.4f}" if v >= 1 else f"${v:.6f}"
def color_for_value(v): return COLOR_GREEN if v >= 0 else COLOR_RED

# ── Logging ───────────────────────────────────────────────────────────────────
def _w(filename, text):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, filename), "a", encoding="utf-8") as f: f.write(text)

def _ts(): return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

def log_trade_entry(mode, asset, direction, price, sl, tp, qty, confidence, features, regime="?"):
    _w("trades.log", f"[{_ts()}] ENTRY | {mode} {asset} {direction} @{price:.4f} SL={sl:.4f} TP={tp:.4f} qty={qty:.6f} conf={confidence:.3f}\n")

def log_trade_exit(mode, asset, direction, entry_price, exit_price, reason, pnl, pnl_pct, duration_min=0):
    _w("trades.log", f"[{_ts()}] EXIT  | {mode} {asset} {direction} entry={entry_price:.4f} exit={exit_price:.4f} {reason} pnl={pnl:+.4f} ({pnl_pct:+.2f}%)\n")

def log_signal_skip(mode, asset, reason):
    _w("trades.log", f"[{_ts()}] SKIP  | {mode} {asset} {reason}\n")

def log_ml_retrain(asset, event, n_samples, accuracy, class_balance="?"):
    _w("ml.log", f"[{_ts()}] ML {event} | {asset} samples={n_samples} acc={accuracy:.4f} classes={class_balance}\n")

def log_ml_predict(asset, confidence, should_trade, features_summary=""):
    _w("ml.log", f"[{_ts()}] ML PREDICT | {asset} conf={confidence:.4f} trade={'YES' if should_trade else 'NO'} {features_summary}\n")

def log_backtest(results):
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    a, tf = results.get("asset","?"), results.get("timeframe","?")
    mode = results.get("params",{}).get("mode","?")
    r = results
    lines = [
        f"{'='*80}", f"BACKTEST {_ts()} | {a} {tf} {mode} | {r.get('candles_tested',0)} candles",
        f"Balance: ${r.get('starting_balance',0):,.2f} → ${r.get('final_balance',0):,.2f}",
        f"Return: {r.get('total_return_pct',0):+.2f}% | Trades: {r.get('total_trades',0)} | WR: {r.get('win_rate',0):.1f}%",
        f"PF: {r.get('profit_factor',0):.3f} | Sharpe: {r.get('sharpe_ratio',0):.3f} | MaxDD: {r.get('max_drawdown_pct',0):.1f}%", "",
    ]
    for i, t in enumerate(r.get("trades", [])):
        pnl = t.get("pnl",0) or 0
        lines.append(f"{i+1:>4} {t.get('entry_price',0):>12.4f} {t.get('exit_price',0):>12.4f} {pnl:>+12.4f} {t.get('exit_reason','?'):>6}")
    lines.append(f"{'='*80}\n")
    _w(f"backtest_{a}_{tf}_{mode}_{ts}.log", "\n".join(lines))
    _w("backtests.log", f"[{_ts()}] {a} {tf} {mode} | {r.get('total_trades',0)} trades WR={r.get('win_rate',0):.1f}% Return={r.get('total_return_pct',0):+.2f}%\n")

def log_mega_backtest(all_results):
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    fn = f"mega_backtest_{ts}.log"
    sr = sorted(all_results, key=lambda r: r.get("total_return_pct",-999), reverse=True)
    profitable = sum(1 for r in sr if r.get("total_return_pct",0) > 0)
    total = len(sr)
    L = [f"MEGA BACKTEST — {_ts()} | {total} combos | Profitable: {profitable}/{total}", ""]
    for i, r in enumerate(sr):
        ret = r.get("total_return_pct",0)
        L.append(f"{i+1:>3}. {r.get('asset','?'):>10} {r.get('timeframe','?'):>5} {r.get('params',{}).get('mode','?'):>10} "
                 f"| {ret:>+8.2f}% WR={r.get('win_rate',0):.0f}% PF={r.get('profit_factor',0):.2f} "
                 f"{'✓' if ret>0 else '✗'}")
    _w(fn, "\n".join(L) + "\n")
    if sr:
        b = sr[0]
        _w("backtests.log", f"[{_ts()}] MEGA | Best: {b.get('asset','?')} {b.get('timeframe','?')} = {b.get('total_return_pct',0):+.2f}%\n")
    return os.path.join(LOG_DIR, fn)

def log_daily_summary(stats, ml_accuracy):
    lines = [f"\n[{_ts()}] ════ DAILY SUMMARY ════"]
    for k, s in stats.items():
        lines.append(f"  {k}: {s.get('total_trades',0)} trades WR={s.get('win_rate',0):.1f}% PnL=${s.get('total_pnl',0):+,.2f}")
    for a, acc in ml_accuracy.items():
        lines.append(f"  ML {a}: acc={acc:.4f}")
    _w("daily.log", "\n".join(lines) + "\n")
