# reset_fresh.py — Run ONCE to wipe all old data and start fresh v17
import os, shutil

PROJECT = os.path.dirname(os.path.abspath(__file__))

# Delete database
db = os.path.join(PROJECT, "data", "trading_bot.db")
if os.path.exists(db): os.remove(db); print(f"Deleted {db}")

# Delete all ML models (v16 and v17)
model_dir = os.path.join(PROJECT, "data", "models")
if os.path.exists(model_dir): shutil.rmtree(model_dir); print(f"Deleted {model_dir}")

# Delete all logs
log_dir = os.path.join(PROJECT, "logs")
if os.path.exists(log_dir): shutil.rmtree(log_dir); print(f"Deleted {log_dir}")

# Delete __pycache__ dirs
for root, dirs, files in os.walk(PROJECT):
    for d in dirs:
        if d == "__pycache__":
            p = os.path.join(root, d)
            shutil.rmtree(p); print(f"Deleted {p}")

# Recreate dirs
os.makedirs(model_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

print("\n✅ Fresh start v17! Wiped trades, ML models, logs.")
print("   First: pip install river")
print("   Then:  run.bat")
