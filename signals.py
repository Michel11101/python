# signals.py — v20. Strict entries, trend-confirmed only, vectorized.
# Root cause fix: previous version generated too many low-quality signals
# causing 10-15% WR. Now requires STRONG multi-factor confluence.

import pandas as pd
import numpy as np
from config import TIMEFRAMES, MODE_TIMEFRAMES

RSI_PERIOD         = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_PERIOD, BB_STD  = 20, 2.0
EMA_FAST, EMA_SLOW = 9, 21
EMA_TREND          = 50   # added: longer trend filter
ATR_PERIOD         = 14
VOLUME_MA_PERIOD   = 20
ADX_PERIOD         = 14
ADX_TREND_THRESHOLD = 25

FEATURE_COLS = [
    "rsi", "stoch_k", "stoch_d", "macd_hist", "macd_signal_norm",
    "bb_pct", "bb_width",
    "ema_cross_norm", "ema_fast_slope", "ema_slow_slope",
    "dist_ema_fast", "dist_ema_slow", "dist_ema_trend",
    "vol_ratio", "vol_3bar", "atr_pct", "atr_ratio",
    "adx", "plus_di", "minus_di", "di_spread",
    "body_pct", "is_bullish", "upper_wick", "lower_wick",
    "rsi_delta", "stoch_delta", "macd_accel", "vol_delta", "adx_delta",
    "close_vs_prev", "close_vs_prev2", "close_vs_prev5",
    "higher_low", "higher_high", "lower_high", "lower_low",
    "inside_bar", "outside_bar", "doji", "trending_score",
    "above_ema_trend",  # price above/below 50 EMA
]

# ── Indicators ────────────────────────────────────────────────────────────────

def compute_rsi(close, period=RSI_PERIOD):
    delta = close.diff()
    ag = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period).mean()
    return 100 - (100 / (1 + ag / al.replace(0, np.nan)))

def compute_stoch_rsi(close, rsi_period=14, stoch_period=14, k_smooth=3, d_smooth=3):
    rsi = compute_rsi(close, rsi_period)
    lo  = rsi.rolling(stoch_period).min()
    hi  = rsi.rolling(stoch_period).max()
    k   = ((rsi - lo) / (hi - lo).replace(0, np.nan)).rolling(k_smooth).mean() * 100
    return k, k.rolling(d_smooth).mean()

def compute_macd(close):
    ef   = close.ewm(span=MACD_FAST, adjust=False).mean()
    es   = close.ewm(span=MACD_SLOW, adjust=False).mean()
    macd = ef - es
    sig  = macd.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return macd, sig, macd - sig

def compute_bollinger(close):
    mid   = close.rolling(BB_PERIOD).mean()
    std   = close.rolling(BB_PERIOD).std()
    up    = mid + BB_STD * std
    lo    = mid - BB_STD * std
    pct   = (close - lo) / (up - lo).replace(0, np.nan)
    width = (up - lo) / mid.replace(0, np.nan) * 100
    return up, mid, lo, pct, width

def compute_emas(close):
    fast  = close.ewm(span=EMA_FAST,  adjust=False).mean()
    slow  = close.ewm(span=EMA_SLOW,  adjust=False).mean()
    trend = close.ewm(span=EMA_TREND, adjust=False).mean()
    return fast, slow, trend

def compute_ema_slope(ema, lookback=5):
    return (ema - ema.shift(lookback)) / ema.shift(lookback).replace(0, np.nan) * 100

def compute_atr(high, low, close, period=ATR_PERIOD):
    pc = close.shift(1)
    tr = pd.concat([high-low, (high-pc).abs(), (low-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, min_periods=period).mean()

def compute_adx(high, low, close, period=ADX_PERIOD):
    ph, pl, pc = high.shift(1), low.shift(1), close.shift(1)
    plus_dm  = (high - ph).where((high-ph > low-pl) & (high-ph > 0), 0.0)
    minus_dm = (pl - low).where((pl-low > high-ph) & (pl-low > 0), 0.0)
    tr  = pd.concat([high-low, (high-pc).abs(), (low-pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period).mean()
    pdi = 100 * plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr.replace(0, np.nan)
    mdi = 100 * minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr.replace(0, np.nan)
    dx  = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/period, min_periods=period).mean(), pdi, mdi

def add_all_indicators(df):
    df = df.copy()
    c, h, l, v, o = df["close"], df["high"], df["low"], df["volume"], df["open"]

    df["rsi"]    = compute_rsi(c)
    df["stoch_k"], df["stoch_d"] = compute_stoch_rsi(c)
    df["macd"], df["macd_signal"], df["macd_hist"] = compute_macd(c)
    df["bb_upper"], df["bb_mid"], df["bb_lower"], df["bb_pct"], df["bb_width"] = compute_bollinger(c)
    df["ema_fast"], df["ema_slow"], df["ema_trend"] = compute_emas(c)
    df["atr"]    = compute_atr(h, l, c)
    df["adx"], df["plus_di"], df["minus_di"] = compute_adx(h, l, c)

    df["ema_cross"]        = df["ema_fast"] - df["ema_slow"]
    df["ema_cross_norm"]   = df["ema_cross"] / df["atr"].replace(0, np.nan)
    df["ema_fast_slope"]   = compute_ema_slope(df["ema_fast"], 5)
    df["ema_slow_slope"]   = compute_ema_slope(df["ema_slow"], 5)
    df["atr_pct"]          = df["atr"] / c.replace(0, np.nan) * 100
    df["atr_ratio"]        = df["atr"] / df["atr"].rolling(20).mean().replace(0, np.nan)
    df["vol_ratio"]        = v / v.rolling(VOLUME_MA_PERIOD).mean().replace(0, np.nan)
    df["vol_3bar"]         = v.rolling(3).mean() / v.rolling(20).mean().replace(0, np.nan)
    df["dist_ema_fast"]    = (c - df["ema_fast"])  / df["atr"].replace(0, np.nan)
    df["dist_ema_slow"]    = (c - df["ema_slow"])  / df["atr"].replace(0, np.nan)
    df["dist_ema_trend"]   = (c - df["ema_trend"]) / df["atr"].replace(0, np.nan)
    df["above_ema_trend"]  = (c > df["ema_trend"]).astype(float)
    df["di_spread"]        = df["plus_di"] - df["minus_di"]
    df["macd_signal_norm"] = df["macd_signal"] / df["atr"].replace(0, np.nan)
    df["trending"]         = df["adx"] > ADX_TREND_THRESHOLD
    df["trending_score"]   = (df["adx"] - 20).clip(0, 40) / 40

    rng  = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    df["body_pct"]    = body / rng
    df["is_bullish"]  = (c > o).astype(float)
    df["upper_wick"]  = (h - pd.concat([c, o], axis=1).max(axis=1)) / rng
    df["lower_wick"]  = (pd.concat([c, o], axis=1).min(axis=1) - l) / rng
    df["doji"]        = (body / rng < 0.1).astype(float)
    df["inside_bar"]  = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    df["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)

    df["close_vs_prev"]  = c.pct_change(1) * 100
    df["close_vs_prev2"] = c.pct_change(2) * 100
    df["close_vs_prev5"] = c.pct_change(5) * 100
    df["higher_low"]     = (l > l.shift(1)).astype(float)
    df["higher_high"]    = (h > h.shift(1)).astype(float)
    df["lower_high"]     = (h < h.shift(1)).astype(float)
    df["lower_low"]      = (l < l.shift(1)).astype(float)

    df["rsi_delta"]   = df["rsi"].diff()
    df["stoch_delta"] = df["stoch_k"].diff()
    df["macd_accel"]  = df["macd_hist"].diff()
    df["vol_delta"]   = df["vol_ratio"].diff()
    df["adx_delta"]   = df["adx"].diff()

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def extract_features(df):
    if len(df) < 6: return {}
    r = df.iloc[-1]
    feats = {}
    for col in FEATURE_COLS:
        try:    feats[col] = round(float(r[col]), 6)
        except: feats[col] = 0.0
    return feats


# ── Vectorized signal scoring ─────────────────────────────────────────────────
# STRICT version: requires HARD GATES before any scoring starts.
# Goal: fewer trades, much higher quality. Target WR 50%+.

def _vec_buy_scores(df, min_score=5):
    rsi     = df["rsi"]
    adx     = df["adx"]
    vol     = df["vol_ratio"]
    atr_pct = df["atr_pct"]
    body    = df["body_pct"]
    is_bull = df["is_bullish"].astype(bool)

    # ── HARD GATES: ALL must pass or score = 0 ───────────────────────────
    # 1. Volatility must be meaningful
    # 2. Volume must be present
    # 3. Trend must have some direction (ADX > 18)
    # 4. Price must be ABOVE the 50 EMA (don't buy downtrends)
    # 5. RSI must not be overbought
    # 6. Slow EMA slope must be rising (macro trend up)
    hard_gate = (
        (atr_pct >= 0.05) &
        (vol >= 0.6) &
        (adx >= 18) &
        (df["above_ema_trend"] == 1) &       # MUST be above 50 EMA
        (rsi < 72) &
        (rsi > 25) &
        (df["ema_slow_slope"] > -0.05)        # not in hard downtrend
    )

    # ── TREND CONFIRMATION (need 2+ for any score) ───────────────────────
    t1 = (df["ema_fast_slope"] > 0.02) & (df["ema_slow_slope"] > 0)
    t2 = (df["macd_hist"] > 0) & (df["macd_hist"] > df["macd_hist"].shift(1))
    t3 = (adx > 22) & (df["plus_di"] > df["minus_di"]) & (df["di_spread"] > 3)
    t4 = (df["ema_cross_norm"] > 0.15)  # meaningful EMA cross, not noise
    t5 = (df["close_vs_prev"] > 0) & (df["close_vs_prev2"] > 0) & (df["close_vs_prev5"] > 0)

    trend_score = t1.astype(int) + t2.astype(int) + t3.astype(int) + t4.astype(int) + t5.astype(int)
    # Hard require at least 2 trend signals — otherwise no trade
    trend_gate = trend_score >= 2

    # ── MOMENTUM (adds to score) ─────────────────────────────────────────
    m1 = (df["stoch_k"] > df["stoch_d"]) & (df["stoch_k"].shift(1) <= df["stoch_d"].shift(1)) & (df["stoch_k"] < 80)
    m2 = (df["macd_hist"] > 0) & (df["macd_hist"].shift(1) <= 0)
    m3 = (rsi > 40) & (rsi < 65) & (df["rsi_delta"] > 1.0)   # meaningful RSI uptick
    m4 = is_bull & (body > 0.50)                               # strong bullish candle
    m5 = (df["stoch_k"] > 50) & (df["stoch_k"].shift(1) < 50) # stoch crossing up through mid

    # ── ENTRY QUALITY (adds to score) ────────────────────────────────────
    s1 = (df["bb_pct"].shift(1) < 0.15) & (df["close_vs_prev"] > 0)  # bounce off lower BB
    s2 = (df["dist_ema_fast"] > -0.3) & (df["dist_ema_fast"] < 1.5)   # not overextended
    s3 = (df["lower_wick"] > 0.35) & is_bull & (body > 0.3)           # rejection wick + bull close
    s4 = (vol > 1.4) & is_bull & (body > 0.4)                         # volume-confirmed bull candle
    s5 = df["higher_low"].astype(bool) & df["higher_high"].astype(bool) & (df["close_vs_prev5"] > 0.5)

    score = (trend_score +
             m1.astype(int) + m2.astype(int) + m3.astype(int) + m4.astype(int) + m5.astype(int) +
             s1.astype(int) + s2.astype(int) + s3.astype(int) + s4.astype(int) + s5.astype(int))

    # Bonus for ideal pullback setup in uptrend
    pullback_bonus = ((rsi < 52) & (df["ema_slow_slope"] > 0.05) & (df["above_ema_trend"] == 1)).astype(int)
    score = score + pullback_bonus

    return score.where(hard_gate & trend_gate & (score >= min_score), 0).fillna(0).astype(int)


def _vec_sell_scores(df, min_score=5):
    rsi     = df["rsi"]
    adx     = df["adx"]
    vol     = df["vol_ratio"]
    atr_pct = df["atr_pct"]
    body    = df["body_pct"]
    is_bear = ~df["is_bullish"].astype(bool)

    # ── HARD GATES ───────────────────────────────────────────────────────
    # Price must be BELOW 50 EMA to short (don't short uptrends)
    hard_gate = (
        (atr_pct >= 0.05) &
        (vol >= 0.6) &
        (adx >= 18) &
        (df["above_ema_trend"] == 0) &       # MUST be below 50 EMA
        (rsi > 28) &
        (rsi < 75) &
        (df["ema_slow_slope"] < 0.05)         # not in hard uptrend
    )

    t1 = (df["ema_fast_slope"] < -0.02) & (df["ema_slow_slope"] < 0)
    t2 = (df["macd_hist"] < 0) & (df["macd_hist"] < df["macd_hist"].shift(1))
    t3 = (adx > 22) & (df["minus_di"] > df["plus_di"]) & (df["di_spread"].abs() > 3)
    t4 = (df["ema_cross_norm"] < -0.15)
    t5 = (df["close_vs_prev"] < 0) & (df["close_vs_prev2"] < 0) & (df["close_vs_prev5"] < 0)

    trend_score = t1.astype(int) + t2.astype(int) + t3.astype(int) + t4.astype(int) + t5.astype(int)
    trend_gate  = trend_score >= 2

    m1 = (df["stoch_k"] < df["stoch_d"]) & (df["stoch_k"].shift(1) >= df["stoch_d"].shift(1)) & (df["stoch_k"] > 20)
    m2 = (df["macd_hist"] < 0) & (df["macd_hist"].shift(1) >= 0)
    m3 = (rsi > 35) & (rsi < 60) & (df["rsi_delta"] < -1.0)
    m4 = is_bear & (body > 0.50)
    m5 = (df["stoch_k"] < 50) & (df["stoch_k"].shift(1) > 50)

    s1 = (df["bb_pct"].shift(1) > 0.85) & (df["close_vs_prev"] < 0)
    s2 = (df["dist_ema_fast"] < 0.3) & (df["dist_ema_fast"] > -1.5)
    s3 = (df["upper_wick"] > 0.35) & is_bear & (body > 0.3)
    s4 = (vol > 1.4) & is_bear & (body > 0.4)
    s5 = df["lower_high"].astype(bool) & df["lower_low"].astype(bool) & (df["close_vs_prev5"] < -0.5)

    score = (trend_score +
             m1.astype(int) + m2.astype(int) + m3.astype(int) + m4.astype(int) + m5.astype(int) +
             s1.astype(int) + s2.astype(int) + s3.astype(int) + s4.astype(int) + s5.astype(int))

    bounce_bonus = ((rsi > 48) & (df["ema_slow_slope"] < -0.05) & (df["above_ema_trend"] == 0)).astype(int)
    score = score + bounce_bonus

    return score.where(hard_gate & trend_gate & (score >= min_score), 0).fillna(0).astype(int)


def precompute_signals(df, min_score=5):
    """Call ONCE on full df. O(n) vectorized. Returns (buy_scores, sell_scores)."""
    return _vec_buy_scores(df, min_score), _vec_sell_scores(df, min_score)


def detect_regime(df):
    c     = df.iloc[-1]
    adx   = float(c["adx"])
    slope = float(c["ema_slow_slope"])
    above = float(c["close"]) > float(c.get("ema_trend", c["ema_slow"]))
    pdi, mdi = float(c["plus_di"]), float(c["minus_di"])
    if adx > 25:
        if pdi > mdi and above and slope > 0:     return "bull_trend"
        if mdi > pdi and not above and slope < 0: return "bear_trend"
    if adx < 20:
        rsi = float(c["rsi"])
        if rsi > 55: return "range_high"
        if rsi < 45: return "range_low"
        return "chop"
    return "bull_trend" if slope > 0.05 else "bear_trend" if slope < -0.05 else "chop"


def spot_buy_signal(df, min_confirms=2, min_score=5):
    if len(df) < 6: return 0
    return int(_vec_buy_scores(df, min_score).iloc[-1])

def spot_sell_signal(df, min_confirms=2, min_score=5):
    if len(df) < 6: return 0
    return int(_vec_sell_scores(df, min_score).iloc[-1])


def evaluate_signal(tf_data, mode="fast", river_n=0):
    return _eval_fast(tf_data, river_n=river_n) if mode == "fast" else _eval_balanced(tf_data)

def _eval_fast(tf_data, river_n=0):
    # Even in fast mode, require score >= 5 always — quality over quantity
    min_score = 7 if river_n >= 100 else 6 if river_n >= 30 else 5
    for tf in ["3m", "1m"]:
        df = tf_data.get(tf)
        if df is None or df.empty or len(df) < 6: continue
        bs = spot_buy_signal(df,  min_score=min_score)
        ss = spot_sell_signal(df, min_score=min_score)
        if bs > 0 and bs >= ss:
            return {"signal": 1,  "score": bs, "tf": tf, "features": extract_features(df), "regime": detect_regime(df)}
        if ss > 0 and ss > bs:
            return {"signal": -1, "score": ss, "tf": tf, "features": extract_features(df), "regime": detect_regime(df)}
    return {"signal": 0, "score": 0, "tf": None, "features": {}, "regime": "?"}

def _eval_balanced(tf_data):
    min_score = 6
    best_score, best_sig, best_df, best_tf = 0, 0, None, None
    for tf in ["15m", "5m"]:
        df = tf_data.get(tf)
        if df is None or df.empty or len(df) < 6: continue
        bs = spot_buy_signal(df,  min_score=min_score)
        ss = spot_sell_signal(df, min_score=min_score)
        if bs > best_score: best_score, best_sig, best_df, best_tf = bs,  1, df, tf
        if ss > best_score: best_score, best_sig, best_df, best_tf = ss, -1, df, tf
    if best_score >= min_score and best_df is not None:
        return {"signal": best_sig, "score": best_score, "tf": best_tf,
                "features": extract_features(best_df), "regime": detect_regime(best_df)}
    return {"signal": 0, "score": 0, "tf": None, "features": {}, "regime": "?"}

def prepare_tf_data(raw_data, asset, mode=None):
    tfs = set(MODE_TIMEFRAMES.get(mode, TIMEFRAMES) if mode else TIMEFRAMES)
    for tf in raw_data.get(asset, {}): tfs.add(tf)
    result = {}
    for tf in tfs:
        df = raw_data.get(asset, {}).get(tf)
        result[tf] = add_all_indicators(df) if df is not None and not df.empty else pd.DataFrame()
    return result
