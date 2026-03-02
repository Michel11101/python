# data_fetcher.py — Binance SPOT data fetching + caching.

import requests, time
import pandas as pd
from config import ASSETS, TIMEFRAMES, CANDLES_TO_FETCH

BASE = "https://api.binance.com/api/v3"
_TF_SEC = {"1m":60,"3m":180,"5m":300,"15m":900,"30m":1800,"1h":3600,"2h":7200,"4h":14400,"1d":86400}
_TF_MS  = {k: v*1000 for k, v in _TF_SEC.items()}
_cache, _fetch_times = {}, {}
_test_mode = False

def set_test_mode(enabled): global _test_mode; _test_mode = enabled

def _parse(raw):
    df = pd.DataFrame(raw, columns=["open_time","open","high","low","close","volume",
        "close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"])
    df = df[["open_time","open","high","low","close","volume"]].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open","high","low","close","volume"]: df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(inplace=True); df.reset_index(drop=True, inplace=True)
    return df

def fetch_klines(symbol, interval, limit=CANDLES_TO_FETCH):
    try:
        r = requests.get(f"{BASE}/klines", params={"symbol":symbol,"interval":interval,"limit":limit}, timeout=10)
        r.raise_for_status(); raw = r.json()
        return _parse(raw) if raw else pd.DataFrame()
    except Exception as e:
        print(f"[Data] Error {symbol} {interval}: {e}"); return pd.DataFrame()

def fetch_current_price(symbol):
    try:
        r = requests.get(f"{BASE}/ticker/price", params={"symbol":symbol}, timeout=5)
        r.raise_for_status(); return float(r.json()["price"])
    except: return 0.0

def _should_refresh(asset, tf):
    now = time.time(); last = _fetch_times.get((asset,tf), 0)
    s = _TF_SEC.get(tf, 60)
    if _test_mode and s <= 300: return (now-last) >= max(3, s*0.05)
    return (now-last) >= max(10, s * (0.5 if s <= 300 else 0.75))

def fetch_all_data(timeframes=None):
    tfs = timeframes or TIMEFRAMES; data = {}
    for asset in ASSETS:
        data[asset] = {}
        for tf in tfs:
            key = (asset, tf)
            if _should_refresh(asset, tf):
                df = fetch_klines(asset, tf)
                if not df.empty: _cache[key] = df; _fetch_times[key] = time.time()
            if key in _cache: data[asset][tf] = _cache[key]
    return data

def _fetch_range_klines(symbol, interval, days=90, progress_cb=None):
    """Paginated fetch for arbitrary day-range of klines."""
    ms_per = _TF_MS.get(interval, 60000)
    end = int(time.time()*1000); start = end - days*86400000
    all_raw, cursor, page = [], start, 0
    label = f"{days}d"
    while cursor < end:
        page += 1
        try:
            r = requests.get(f"{BASE}/klines", params={"symbol":symbol,"interval":interval,
                "startTime":cursor,"endTime":end,"limit":1000}, timeout=15)
            r.raise_for_status(); raw = r.json()
        except Exception as e:
            print(f"[Data] {label} page {page} error: {e}"); break
        if not raw: break
        all_raw.extend(raw); cursor = int(raw[-1][0]) + ms_per
        if progress_cb: progress_cb(f"Fetching {symbol} {interval}... page {page} ({len(all_raw)} candles)")
        if len(raw) < 1000: break
        time.sleep(0.05)
    if not all_raw: return pd.DataFrame()
    df = _parse(all_raw); df.drop_duplicates(subset=["open_time"], inplace=True)
    df.sort_values("open_time", inplace=True); df.reset_index(drop=True, inplace=True)
    return df

def fetch_3month_klines(symbol, interval, progress_cb=None):
    return _fetch_range_klines(symbol, interval, days=90, progress_cb=progress_cb)

def fetch_5month_klines(symbol, interval, progress_cb=None):
    """Fetch ~5 months (150 days) of klines using paginated requests."""
    return _fetch_range_klines(symbol, interval, days=150, progress_cb=progress_cb)

_api_check = {"time": 0, "ok": False}
def check_api_connection():
    now = time.time()
    if now - _api_check["time"] < 60: return _api_check["ok"]
    try: ok = requests.get(f"{BASE}/ping", timeout=5).status_code == 200
    except: ok = False
    _api_check.update({"time": now, "ok": ok}); return ok
