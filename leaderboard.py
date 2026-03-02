# leaderboard.py — Persist backtest run history for the leaderboard panel.
# Each run (single or mega) saves its best result so we can track ML improvement.

import os, json, time

DATA_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HISTORY_FILE = os.path.join(DATA_DIR, "run_history.json")


def load_history():
    """Return list of run entries, oldest first."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_run(run_type, best_asset, best_return_pct, best_tf="", best_mode="",
             total_results=0, profitable=0, ml_learned=0, ml_filtered=0):
    """
    Append a run entry to history and return (run_number, entry).

    run_type       : "single" or "mega"
    best_asset     : e.g. "BTCUSDT"
    best_return_pct: float, best return % achieved in this run
    """
    history = load_history()
    run_num = len(history) + 1
    entry = {
        "run":            run_num,
        "ts":             time.time(),
        "type":           run_type,
        "best_asset":     best_asset,
        "best_return_pct": round(float(best_return_pct), 3),
        "best_tf":        best_tf,
        "best_mode":      best_mode,
        "total_results":  total_results,
        "profitable":     profitable,
        "ml_learned":     ml_learned,
        "ml_filtered":    ml_filtered,
    }
    history.append(entry)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return run_num, entry


def clear_history():
    """Wipe all run history (overwrite with empty list)."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)
    except Exception:
        pass
