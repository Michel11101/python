# database.py — SQLite DB + performance stats. Single import for all data access.

import sqlite3, os, csv, json
import numpy as np
import pandas as pd
from datetime import datetime
from config import DB_PATH, STARTING_BALANCE, ASSETS

def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def _dict_row(cursor, row):
    return {d[0]: row[i] for i, d in enumerate(cursor.description)}

def initialize_db():
    c = _conn(); cur = c.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset TEXT, direction TEXT, entry_price REAL, stop_loss REAL,
            take_profit REAL, quantity REAL, entry_time TEXT,
            exit_price REAL, exit_time TEXT, exit_reason TEXT,
            pnl REAL, pnl_pct REAL, ml_confidence REAL,
            features_json TEXT, mode TEXT, status TEXT DEFAULT 'open'
        );
        CREATE TABLE IF NOT EXISTS equity (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, balance REAL
        );
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS ml_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            asset TEXT, event TEXT, details TEXT
        );
    """)
    c.commit(); c.close()

def get_state(key, default=None):
    c = _conn(); c.row_factory = _dict_row
    r = c.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone(); c.close()
    if r: return type(default)(r["value"]) if default is not None else r["value"]
    return default

def set_state(key, value):
    c = _conn(); c.execute("INSERT OR REPLACE INTO state (key,value) VALUES (?,?)", (key, str(value))); c.commit(); c.close()

def insert_trade(asset, direction, entry_price, sl, tp, qty, entry_time, confidence, features, mode="fast"):
    fj = json.dumps(features) if isinstance(features, dict) else str(features)
    c = _conn(); cur = c.cursor()
    cur.execute("INSERT INTO trades (asset,direction,entry_price,stop_loss,take_profit,quantity,entry_time,ml_confidence,features_json,mode,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (asset, direction, entry_price, sl, tp, qty, entry_time, confidence, fj, mode, "open"))
    tid = cur.lastrowid; c.commit(); c.close(); return tid

def close_trade(tid, exit_price, reason, pnl, pnl_pct):
    c = _conn()
    c.execute("UPDATE trades SET exit_price=?,exit_time=?,exit_reason=?,pnl=?,pnl_pct=?,status='closed' WHERE id=?",
              (exit_price, datetime.utcnow().isoformat(), reason, pnl, pnl_pct, tid))
    c.commit(); c.close()

def update_trade_stop(tid, new_sl):
    c = _conn(); c.execute("UPDATE trades SET stop_loss=? WHERE id=?", (new_sl, tid)); c.commit(); c.close()

def get_open_trades():
    c = _conn(); c.row_factory = _dict_row
    r = c.execute("SELECT * FROM trades WHERE status='open'").fetchall(); c.close(); return r

def get_closed_trades(asset=None):
    c = _conn(); c.row_factory = _dict_row
    q = "SELECT * FROM trades WHERE status='closed'" + (" AND asset=?" if asset else "") + " ORDER BY id"
    r = c.execute(q, (asset,) if asset else ()).fetchall(); c.close(); return r

def get_recent_trades(n=50):
    c = _conn(); c.row_factory = _dict_row
    r = c.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (n,)).fetchall(); c.close(); return r

def record_equity(balance):
    c = _conn(); c.execute("INSERT INTO equity (timestamp,balance) VALUES (?,?)", (datetime.utcnow().isoformat(), balance)); c.commit(); c.close()

def get_equity_curve():
    c = _conn(); df = pd.read_sql_query("SELECT * FROM equity ORDER BY id", c); c.close(); return df

def log_ml_event(asset, event, details=""):
    c = _conn(); c.execute("INSERT INTO ml_events (timestamp,asset,event,details) VALUES (?,?,?,?)",
                           (datetime.utcnow().isoformat(), asset, event, details)); c.commit(); c.close()

def export_trades_csv(path):
    trades = get_closed_trades()
    if not trades: return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=trades[0].keys()); w.writeheader(); w.writerows(trades)

# ── Stats ─────────────────────────────────────────────────────────────────────
def _empty_stats():
    return {"total_trades":0,"wins":0,"losses":0,"win_rate":0,"total_pnl":0,"total_return_pct":0,
            "avg_win":0,"avg_loss":0,"profit_factor":0,"sharpe_ratio":0,"max_drawdown":0,
            "avg_duration_min":0,"best_trade":None,"worst_trade":None}

def compute_stats(asset=None):
    trades = get_closed_trades(asset)
    if not trades: return _empty_stats()
    pnls = [t["pnl"] for t in trades if t["pnl"] is not None]
    if not pnls: return _empty_stats()
    wins = [p for p in pnls if p > 0]; losses = [p for p in pnls if p <= 0]
    tp = sum(pnls); wr = len(wins)/len(pnls)*100
    pf = sum(wins)/abs(sum(losses)) if losses and sum(losses) else 0
    eq = np.cumsum([STARTING_BALANCE] + pnls)
    mdd = float(np.max(np.maximum.accumulate(eq) - eq))
    sharpe = 0
    if len(pnls) >= 2:
        pcts = [t["pnl_pct"] for t in trades if t["pnl_pct"] is not None]
        s = np.std(pcts)
        if s > 0: sharpe = float(np.mean(pcts) / s * np.sqrt(252))
    durs = []
    for t in trades:
        try: durs.append((datetime.fromisoformat(t["exit_time"]) - datetime.fromisoformat(t["entry_time"])).total_seconds()/60)
        except: pass
    return {"total_trades":len(pnls),"wins":len(wins),"losses":len(losses),
            "win_rate":round(wr,2),"total_pnl":round(tp,4),"total_return_pct":round(tp/STARTING_BALANCE*100,2),
            "avg_win":round(sum(wins)/len(wins),4) if wins else 0,
            "avg_loss":round(sum(losses)/len(losses),4) if losses else 0,
            "profit_factor":round(pf,3),"sharpe_ratio":round(sharpe,3),"max_drawdown":round(mdd,4),
            "avg_duration_min":round(np.mean(durs),1) if durs else 0,
            "best_trade":max(trades,key=lambda t:t["pnl"] or 0),
            "worst_trade":min(trades,key=lambda t:t["pnl"] or 0)}

def compute_all_stats():
    r = {"ALL": compute_stats()}
    for a in ASSETS: r[a] = compute_stats(a)
    return r
