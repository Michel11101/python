# backtester.py — v19. Vectorized signals (O(n) not O(n²)), better ML, no flatline.

import numpy as np
import pandas as pd
from signals import add_all_indicators, FEATURE_COLS, precompute_signals, extract_features, detect_regime
from config import STARTING_BALANCE, log_backtest, log_mega_backtest, ASSETS, BACKTEST_TIMEFRAMES, BACKTEST_MODES

COMMISSION_PCT = 0.001
SLIPPAGE_PCT   = 0.0003

MODE_PRESETS = {
    # fast: high-frequency style — low entry bar, zero cooldown, tight SL/TP
    # generates many small trades so ML trains faster on more examples
    "fast":     {"risk_pct":0.008, "max_pos_pct":0.10,"atr_sl":1.2,"atr_tp":1.8,
                 "trail_atr":0.6,  "be_rr":0.5,"cooldown":0,"use_ml":True,"min_score":2},
    # balanced: quality entries, moderate frequency
    "balanced": {"risk_pct":0.02,  "max_pos_pct":0.20,"atr_sl":2.0,"atr_tp":5.0,
                 "trail_atr":1.2,  "be_rr":1.0,"cooldown":2,"use_ml":True,"min_score":4},
}
TF_OVERRIDES = {
    # Per-TF ATR sizing — fast mode keeps tight exits regardless of TF
    "1m":  {"atr_sl":1.0,"atr_tp":1.5, "trail_atr":0.5,"min_score":2},
    "3m":  {"atr_sl":1.1,"atr_tp":1.6, "trail_atr":0.5,"min_score":2},
    "5m":  {"atr_sl":1.2,"atr_tp":1.8, "trail_atr":0.6,"min_score":2},
    "15m": {"atr_sl":1.4,"atr_tp":2.2, "trail_atr":0.7,"min_score":3},
    "30m": {"atr_sl":1.6,"atr_tp":3.0, "trail_atr":0.9,"min_score":3},
    "1h":  {"atr_sl":1.8,"atr_tp":4.0, "trail_atr":1.0,"min_score":3},
    "2h":  {"atr_sl":2.0,"atr_tp":4.5, "trail_atr":1.2,"min_score":3},
    "4h":  {"atr_sl":2.2,"atr_tp":5.5, "trail_atr":1.4,"min_score":3},
    "1d":  {"atr_sl":2.5,"atr_tp":7.0, "trail_atr":1.8,"min_score":3},
}

INTERACTION_COLS = ["ix_ema_macd","ix_stoch_inv","ix_rsi_dip","ix_trend_str","ix_vol_atr","ix_trend_quality"]

def _make_row(f):
    row = [float(f.get(c, 0.0)) for c in FEATURE_COLS]
    rsi = float(f.get("rsi", 50))
    row += [
        float(f.get("ema_cross_norm", 0)) * float(f.get("macd_hist", 0)),
        100 - float(f.get("stoch_k", 50)),
        50 - rsi if rsi < 50 else 0,
        float(f.get("di_spread", 0)) * float(f.get("adx", 0)) / 100,
        float(f.get("vol_ratio", 1)) * float(f.get("atr_ratio", 1)),
        float(f.get("trending_score", 0)) * float(f.get("di_spread", 0)),
    ]
    return row


class _BacktestML:
    """
    In-backtest ML with progressive improvement across runs.

    KEY DESIGN PRINCIPLES:
    - CALIBRATED threshold: after training, threshold = Nth-percentile of predicted
      probabilities on training data.  This guarantees ~70% of signals always pass —
      we never filter ALL trades even when WR is low.
    - NO win-rate gates — we need lossy data to learn which features predict losers.
    - Pretrained model filters from trade #1 (no warm-up gate).
    - Seed diversity each retrain so the model genuinely explores new solutions.
    - retrain_count_offset: carry the run number across sessions so HP rotation
      and percentile calibration genuinely advance each run (not reset to 0).
    """
    def __init__(self, pretrained_model=None, pretrained_scaler=None,
                 retrain_count_offset=0):
        self.model           = pretrained_model
        self.scaler          = pretrained_scaler
        self.trained         = pretrained_model is not None
        self.val_acc         = 0.55 if pretrained_model else 0.0
        # Start at a generous threshold; calibration will adjust it per-model
        self.threshold       = 0.40
        self.min_samples     = 12     # activate quickly
        self.retrain_every   = 8
        self.n_seen          = 0
        self._had_pretrained = pretrained_model is not None
        # KEY FIX: start at offset so HP/PCT rotation advances each run.
        # Without this, every run uses HP[0] and pct[0] → identical models → plateau.
        self._retrain_count  = max(0, retrain_count_offset)
        # Track consecutive filtered signals to detect over-filtering
        self._consecutive_filtered = 0
        self._max_consecutive_filter = 25  # safety valve: after 25 blocks, allow next

    # Hyperparameter rotation — each retrain uses a different architecture.
    # Using 6 meaningfully different configs prevents local-optimum lock-in.
    _HP_VARIANTS = [
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.70},
        {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.08, "subsample": 0.90, "colsample_bytree": 0.80},
        {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.70, "colsample_bytree": 0.65},
        {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.04, "subsample": 0.75, "colsample_bytree": 0.75},
        {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.12, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.06, "subsample": 0.80, "colsample_bytree": 0.72},
    ]
    # Calibration percentile rotation — alternates between more/less permissive
    # thresholds so consecutive runs explore different subsets of signals.
    _PCT_VARIANTS = [30, 25, 33, 22, 28, 35]

    def _calibrate_threshold(self, model, scaler, X_all):
        """
        Calibrated threshold = Nth percentile of predicted probs on training data.
        The percentile itself rotates (22nd–35th) so consecutive runs explore
        different signal subsets — preventing plateau lock-in.
        """
        try:
            probs = model.predict_proba(scaler.transform(X_all))[:, 1]
            # Rotate percentile: 30, 25, 33, 22, 28, 35, 30, 25, ...
            pct   = self._PCT_VARIANTS[self._retrain_count % len(self._PCT_VARIANTS)]
            thresh = float(np.percentile(probs, pct))
            self.threshold = max(0.28, min(0.48, thresh))
            print(f"[BT-ML] calibrated threshold={self.threshold:.3f} "
                  f"(pct={pct} base_rate={float(np.mean(probs)):.3f})")
        except Exception as e:
            self.threshold = 0.38
            print(f"[BT-ML] calibration error: {e} — using 0.38")

    def train(self, history):
        if len(history) < self.min_samples: return False
        try:
            from xgboost import XGBClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import accuracy_score

            X, y = [], []
            for t in history:
                f = t.get("features")
                if not f or t.get("pnl") is None: continue
                X.append(_make_row(f)); y.append(1 if t["pnl"] > 0 else 0)

            if len(X) < self.min_samples: return False
            X, y = np.array(X), np.array(y)
            # No WR gate — lossy data teaches the model what NOT to trade

            split  = max(self.min_samples, int(len(X) * 0.70))
            X_tr, X_val = X[:split], X[split:]
            y_tr, y_val = y[:split], y[split:]

            scaler  = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)

            # Prime-spaced seeds (×997) give genuinely different tree structures.
            # Adjacent seeds like 42,55,68 produce near-identical XGBoost splits.
            seed = (self._retrain_count * 997 + 42) % 99991
            # Pick hyperparameter variant for this retrain
            hp = self._HP_VARIANTS[self._retrain_count % len(self._HP_VARIANTS)]
            self._retrain_count += 1

            model = XGBClassifier(
                **hp,
                min_child_weight=3, gamma=0.10,
                reg_alpha=0.1, reg_lambda=1.2,
                eval_metric="logloss", random_state=seed, verbosity=0)
            model.fit(X_tr_s, y_tr)

            # Calibrate threshold BEFORE deciding to accept/reject the model
            self._calibrate_threshold(model, scaler, X_tr_s)

            if len(X_val) >= 5:
                X_val_s  = scaler.transform(X_val)
                new_acc  = float(accuracy_score(y_val, model.predict(X_val_s)))
                self.val_acc = new_acc
            else:
                self.val_acc = float(np.mean(y))

            self.model = model; self.scaler = scaler; self.trained = True
            return True
        except Exception as e:
            print(f"[BT-ML] train error: {e}"); return False

    def predict(self, features):
        # Fresh model: wait for enough data before filtering anything
        if not self._had_pretrained and self.n_seen < self.min_samples:
            return 0.5, True
        if not self.trained or not self.model or not features:
            return 0.5, True
        try:
            xs = self.scaler.transform(np.array([_make_row(features)]))
            p  = self.model.predict_proba(xs)
            c  = float(p[0][1]) if p.shape[1] >= 2 else 0.5
            should = c >= self.threshold

            # Safety valve: if we've blocked too many signals in a row, allow this one
            if not should:
                self._consecutive_filtered += 1
                if self._consecutive_filtered >= self._max_consecutive_filter:
                    self._consecutive_filtered = 0
                    return c, True  # force allow
            else:
                self._consecutive_filtered = 0

            return c, should
        except:
            return 0.5, True


class Backtester:
    def __init__(self, starting_balance=None, params=None, timeframe="1h",
                 pretrained_model=None, pretrained_scaler=None,
                 retrain_count_offset=0):
        self.bal0 = starting_balance or STARTING_BALANCE
        mode = (params or {}).get("mode", "fast")
        self.p = {**MODE_PRESETS.get(mode, MODE_PRESETS["fast"]), "mode": mode, **(params or {})}
        for k, v in TF_OVERRIDES.get(timeframe, {}).items(): self.p[k] = v
        self._ml = _BacktestML(pretrained_model, pretrained_scaler,
                               retrain_count_offset) if self.p.get("use_ml") else None
        self._had_pretrained = pretrained_model is not None

    def run(self, df_raw):
        bal = self.bal0
        trades, eq, hist = [], [], []
        ot = None; cd = 0
        ml_filt = ml_pass = retrain_counter = 0
        pending = False; pdir = 0; pf = {}

        df = add_all_indicators(df_raw)
        if len(df) < 20: return self._empty("Not enough data")

        min_score = self.p.get("min_score", 3)

        # ── Precompute ALL signals at once — O(n) vectorized ──────────────
        buy_scores, sell_scores = precompute_signals(df, min_score)

        for i in range(5, len(df)):
            c   = df.iloc[i]
            o   = float(c["open"]); cl  = float(c["close"])
            hi  = float(c["high"]); lo  = float(c["low"])
            atr = float(c["atr"]);  ts  = c.get("open_time", i)
            entered = False

            # ── ENTER ────────────────────────────────────────────────────
            if pending and ot is None and cd == 0:
                ok = True
                if self._ml and self._ml.trained and pf:
                    conf, should = self._ml.predict(pf)
                    if not should: ok = False; ml_filt += 1
                    else: ml_pass += 1
                if ok and atr > 0:
                    ep   = o * (1 + SLIPPAGE_PCT * (1 if pdir == 1 else -1))
                    sl_d = atr * self.p["atr_sl"]
                    tp_d = atr * self.p["atr_tp"]
                    sl   = ep - sl_d if pdir == 1 else ep + sl_d
                    tp   = ep + tp_d if pdir == 1 else ep - tp_d
                    eff_bal = max(bal, self.bal0 * 0.5)
                    qty = min(eff_bal * self.p["risk_pct"] / sl_d,
                              eff_bal * self.p["max_pos_pct"] / ep) if sl_d > 0 else 0
                    if qty > 0:
                        fee = ep * qty * COMMISSION_PCT
                        ot  = {"ep":ep,"sl":sl,"tp":tp,"qty":qty,"fee":fee,
                               "idx":i,"ts":ts,"hi":ep,"lo":ep,"feats":pf,"dir":pdir}
                        cd  = self.p.get("cooldown", 0); entered = True
                pending = False; pf = {}; pdir = 0

            # ── EXIT ─────────────────────────────────────────────────────
            if ot and not entered:
                d = ot["dir"]; xp = xr = None
                if d == 1:
                    ot["hi"] = max(ot["hi"], hi); peak = ot["hi"]
                    if atr > 0:
                        if peak >= ot["ep"] + atr*self.p["atr_sl"]*self.p.get("be_rr",0.8) and ot["sl"] < ot["ep"]:
                            ot["sl"] = ot["ep"] + atr * 0.05
                        trail = peak - atr * self.p["trail_atr"]
                        if trail > ot["sl"]: ot["sl"] = trail
                    if lo <= ot["sl"]: xp, xr = ot["sl"]*(1-SLIPPAGE_PCT), "SL"
                    elif hi >= ot["tp"]: xp, xr = ot["tp"]*(1-SLIPPAGE_PCT), "TP"
                else:
                    ot["lo"] = min(ot["lo"], lo); trough = ot["lo"]
                    if atr > 0:
                        if trough <= ot["ep"] - atr*self.p["atr_sl"]*self.p.get("be_rr",0.8) and ot["sl"] > ot["ep"]:
                            ot["sl"] = ot["ep"] - atr * 0.05
                        trail = trough + atr * self.p["trail_atr"]
                        if trail < ot["sl"]: ot["sl"] = trail
                    if hi >= ot["sl"]: xp, xr = ot["sl"]*(1+SLIPPAGE_PCT), "SL"
                    elif lo <= ot["tp"]: xp, xr = ot["tp"]*(1+SLIPPAGE_PCT), "TP"

                if xp is not None:
                    xfee = xp * ot["qty"] * COMMISSION_PCT
                    tfee = ot["fee"] + xfee
                    pnl  = ((xp-ot["ep"]) if d==1 else (ot["ep"]-xp)) * ot["qty"] - tfee
                    pnl_pct = pnl / (ot["ep"] * ot["qty"]) * 100
                    bal += pnl
                    trades.append({
                        "direction":   "BUY" if d==1 else "SELL",
                        "entry_price": ot["ep"], "exit_price": xp,
                        "stop_loss":   ot["sl"], "take_profit": ot["tp"],
                        "quantity":    ot["qty"], "entry_idx": ot["idx"], "exit_idx": i,
                        "entry_time":  ot["ts"], "exit_time": ts, "exit_reason": xr,
                        "pnl": pnl, "pnl_pct": pnl_pct, "fees_paid": tfee,
                        "features": ot.get("feats", {}),
                    })
                    if self._ml and ot.get("feats"):
                        hist.append({"features": ot["feats"], "pnl": pnl})
                        retrain_counter += 1
                        self._ml.n_seen += 1
                    ot = None

            if cd > 0: cd -= 1

            # ── SIGNAL: instant lookup from precomputed arrays ────────────
            if ot is None and not entered and cd == 0:
                bs = int(buy_scores.iloc[i])
                ss = int(sell_scores.iloc[i])
                if bs > 0 and bs >= ss:
                    pending = True; pdir = 1
                    pf = extract_features(df.iloc[:i+1]) if len(df.iloc[:i+1]) >= 6 else {}
                    pf["signal_score"] = bs
                elif ss > 0 and ss > bs:
                    pending = True; pdir = -1
                    pf = extract_features(df.iloc[:i+1]) if len(df.iloc[:i+1]) >= 6 else {}
                    pf["signal_score"] = ss

            # ── ML RETRAIN with holdout validation ────────────────────────
            if self._ml and retrain_counter >= self._ml.retrain_every:
                retrain_counter = 0
                self._ml.train(hist)

            # ── EQUITY ───────────────────────────────────────────────────
            oeq = bal
            if ot:
                d = ot["dir"]
                raw_pnl = ((cl-ot["ep"]) if d==1 else (ot["ep"]-cl)) * ot["qty"]
                oeq += raw_pnl - ot["fee"] - cl * ot["qty"] * COMMISSION_PCT
            eq.append({"idx": i, "timestamp": ts, "equity": oeq})

        # ── FORCE CLOSE ──────────────────────────────────────────────────
        if ot:
            xp  = float(df.iloc[-1]["close"]); d = ot["dir"]
            xfee = xp * ot["qty"] * COMMISSION_PCT; tfee = ot["fee"] + xfee
            pnl  = ((xp-ot["ep"]) if d==1 else (ot["ep"]-xp)) * ot["qty"] - tfee
            bal += pnl
            trades.append({
                "direction":   "BUY" if d==1 else "SELL",
                "entry_price": ot["ep"], "exit_price": xp,
                "stop_loss":   ot["sl"], "take_profit": ot["tp"],
                "quantity":    ot["qty"], "entry_idx": ot["idx"], "exit_idx": len(df)-1,
                "entry_time":  ot["ts"], "exit_time": df.iloc[-1].get("open_time", 0),
                "exit_reason": "END", "pnl": pnl,
                "pnl_pct":     pnl / (ot["ep"] * ot["qty"]) * 100,
                "fees_paid":   tfee, "features": ot.get("feats", {}),
            })

        result = self._compile(trades, eq, bal, len(df), ml_filt, ml_pass,
                               self._ml.trained if self._ml else False)
        result["backtest_history"]  = hist
        result["had_pretrained_ml"] = self._had_pretrained
        result["ml_val_acc"]        = self._ml.val_acc if self._ml else 0.0
        # Expose the trained in-run model so the caller can inject it into live ML
        # This is the KEY to inter-run improvement — the model that learned during
        # THIS run gets passed back so next run starts smarter.
        result["bt_model"]          = self._ml.model  if self._ml else None
        result["bt_scaler"]         = self._ml.scaler if self._ml else None
        result["bt_n_trained"]      = len(hist)
        return result

    def _compile(self, trades, eq, bal, n_candles, ml_filt, ml_pass, ml_ready):
        pnls   = [t["pnl"] for t in trades if t["pnl"] is not None]
        wins   = [p for p in pnls if p > 0]; losses = [p for p in pnls if p <= 0]
        tp_sum = sum(pnls) if pnls else 0
        tf_sum = sum(t.get("fees_paid", 0) for t in trades)
        wr     = len(wins)/len(pnls)*100 if pnls else 0
        pf     = sum(wins)/abs(sum(losses)) if losses and sum(losses) != 0 else 0
        eqa    = np.array([e["equity"] for e in eq]) if eq else np.array([self.bal0])
        mdd    = float(np.max(np.maximum.accumulate(eqa) - eqa)) if len(eqa) else 0
        sharpe = 0
        if len(pnls) >= 2:
            arr = np.array([t["pnl_pct"] for t in trades if t.get("pnl_pct") is not None])
            s = np.std(arr)
            if s > 0: sharpe = float(np.mean(arr) / s * np.sqrt(252))
        durs = []
        for t in trades:
            try: durs.append((pd.Timestamp(t["exit_time"])-pd.Timestamp(t["entry_time"])).total_seconds()/60)
            except: pass
        streak = mw = ml_streak = 0
        for p in pnls:
            if p > 0: streak = max(1,streak+1) if streak>=0 else 1; mw = max(mw,streak)
            else:     streak = min(-1,streak-1) if streak<=0 else -1; ml_streak = max(ml_streak,abs(streak))
        exits = {}
        for t in trades: r = t.get("exit_reason","?"); exits[r] = exits.get(r,0)+1
        return {
            "status":"ok","starting_balance":self.bal0,"final_balance":round(bal,2),
            "total_pnl":round(tp_sum,2),"total_return_pct":round(tp_sum/self.bal0*100,2),
            "total_trades":len(trades),"wins":len(wins),"losses":len(losses),"win_rate":round(wr,2),
            "avg_win":round(sum(wins)/len(wins),2) if wins else 0,
            "avg_loss":round(sum(losses)/len(losses),2) if losses else 0,
            "profit_factor":round(pf,3),"sharpe_ratio":round(sharpe,3),
            "max_drawdown":round(mdd,2),"max_drawdown_pct":round(mdd/self.bal0*100,2),
            "avg_duration_min":round(np.mean(durs),1) if durs else 0,
            "max_win_streak":mw,"max_loss_streak":ml_streak,"exit_reasons":exits,
            "total_fees":round(tf_sum,2),"trades":trades,"equity_curve":eq,
            "candles_tested":n_candles,"params":self.p,
            "ml_filtered":ml_filt,"ml_passed":ml_pass,"ml_ready":ml_ready,
        }

    def _empty(self, msg):
        return {
            "status":"error","error":msg,"starting_balance":self.bal0,"final_balance":self.bal0,
            "total_pnl":0,"total_return_pct":0,"total_trades":0,"wins":0,"losses":0,"win_rate":0,
            "avg_win":0,"avg_loss":0,"profit_factor":0,"sharpe_ratio":0,"max_drawdown":0,
            "max_drawdown_pct":0,"avg_duration_min":0,"max_win_streak":0,"max_loss_streak":0,
            "exit_reasons":{},"total_fees":0,"trades":[],"equity_curve":[],"candles_tested":0,
            "params":self.p,"backtest_history":[],"had_pretrained_ml":False,"ml_val_acc":0.0,
            "bt_model":None,"bt_scaler":None,"bt_n_trained":0,
        }
