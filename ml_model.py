# ml_model.py — River online learner + XGBoost ensemble. Per-asset models.

import os, pickle, time, json, traceback
import numpy as np
from collections import deque
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from database import get_closed_trades, log_ml_event, get_state, set_state
from signals import FEATURE_COLS
from config import ASSETS, MODEL_DIR, ML_CFG, log_ml_retrain, log_ml_predict

ENGINEERED  = ["tf_agreement", "tf_buy_votes"]
INTERACTION = ["momentum_product", "stoch_oversold", "rsi_dip_depth", "trend_strength"]

try:
    from river import linear_model
    RIVER_AVAILABLE = True
except Exception as e:
    RIVER_AVAILABLE = False
    print(f"[ML] River unavailable ({type(e).__name__}: {e}) — Falling back to XGBoost-only.")

def _all_features():  return FEATURE_COLS + ENGINEERED + INTERACTION
def _model_path(a):   return os.path.join(MODEL_DIR, f"v18_{a}.pkl")
def _river_path(a):   return os.path.join(MODEL_DIR, f"v18_river_{a}.pkl")

def _trades_to_xy(trades):
    all_cols = FEATURE_COLS + ENGINEERED
    rows, labels = [], []
    for t in trades:
        fj, pnl = t.get("features_json"), t.get("pnl")
        if not fj or pnl is None: continue
        try:
            f = json.loads(fj) if isinstance(fj, str) else fj
            row = [float(f.get(c, 0.0)) for c in all_cols]
            row += [float(f.get("ema_cross",0))*float(f.get("macd_hist",0)),
                    100-float(f.get("stoch_k",50)),
                    50-float(f.get("rsi",50)) if float(f.get("rsi",50))<50 else 0,
                    float(f.get("di_spread",0))*float(f.get("adx",0))/100]
            rows.append(row); labels.append(1 if float(pnl) > 0 else 0)
        except: continue
    return (np.array(rows), np.array(labels)) if rows else (None, None)

def _to_river_dict(features):
    all_cols = FEATURE_COLS + ENGINEERED
    d = {c: float(features.get(c, 0.0)) for c in all_cols}
    d["momentum_product"] = float(features.get("ema_cross",0)) * float(features.get("macd_hist",0))
    d["stoch_oversold"]   = 100 - float(features.get("stoch_k",50))
    rsi = float(features.get("rsi",50))
    d["rsi_dip_depth"]    = 50 - rsi if rsi < 50 else 0
    d["trend_strength"]   = float(features.get("di_spread",0)) * float(features.get("adx",0)) / 100
    return d


class MLModel:
    def __init__(self):
        self._xgb_models, self._xgb_scalers = {}, {}
        self._river_models, self._river_ready = {}, {}
        self._cv_acc, self._feat_imp = {}, {}
        self._n_trained, self._river_n = {}, {}
        self._trade_counts, self._last_retrain, self._retrain_count = {}, {}, {}
        self._recent, self._dynamic_thresh = {}, {}
        self._mode = "fast"
        for a in ASSETS:
            self._cv_acc[a] = self._n_trained[a] = self._river_n[a] = 0
            self._trade_counts[a] = self._last_retrain[a] = self._retrain_count[a] = 0
            self._feat_imp[a] = {}; self._river_ready[a] = False
            self._recent[a] = deque(maxlen=30)
            self._dynamic_thresh[a] = ML_CFG["fast"]["min_conf"]
            self._init_river(a); self._load_xgb(a); self._load_river(a)

    def _init_river(self, asset):
        if not RIVER_AVAILABLE: self._river_models[asset] = None; return
        try:
            self._river_models[asset] = linear_model.LogisticRegression(l2=0.1)
        except Exception as e:
            print(f"[ML] River init error {asset}: {e}"); self._river_models[asset] = None

    def set_mode(self, mode):
        self._mode = mode
        for a in ASSETS:
            if not self._recent[a]: self._dynamic_thresh[a] = ML_CFG.get(mode, ML_CFG["fast"])["min_conf"]

    @property
    def _cfg(self): return ML_CFG.get(self._mode, ML_CFG["fast"])
    def _min_conf(self, asset): return self._dynamic_thresh.get(asset, self._cfg["min_conf"])

    def _load_xgb(self, asset):
        for prefix in ["v18", "v17", "v16"]:
            p = os.path.join(MODEL_DIR, f"{prefix}_{asset}.pkl")
            if os.path.exists(p):
                try:
                    with open(p,"rb") as f: d = pickle.load(f)
                    self._xgb_models[asset]  = d.get("model")
                    self._xgb_scalers[asset] = d.get("scaler")
                    self._n_trained[asset]   = d.get("n_trained", 0)
                    self._feat_imp[asset]    = d.get("importances", {})
                    break
                except: pass
        t = get_state(f"thresh_{asset}")
        if t: self._dynamic_thresh[asset] = float(t)

    def _save_xgb(self, asset):
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(_model_path(asset),"wb") as f:
            pickle.dump({"model":self._xgb_models.get(asset),"scaler":self._xgb_scalers.get(asset),
                         "n_trained":self._n_trained.get(asset,0),"importances":self._feat_imp.get(asset,{})}, f)

    def _load_river(self, asset):
        p = _river_path(asset)
        if os.path.exists(p) and RIVER_AVAILABLE:
            try:
                with open(p,"rb") as f: d = pickle.load(f)
                self._river_models[asset] = d.get("model")
                self._river_n[asset]      = d.get("n_updates", 0)
                self._river_ready[asset]  = d.get("ready", False)
            except: pass

    def _save_river(self, asset):
        if not RIVER_AVAILABLE: return
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(_river_path(asset),"wb") as f:
            pickle.dump({"model":self._river_models.get(asset),
                         "n_updates":self._river_n.get(asset,0),
                         "ready":self._river_ready.get(asset,False)}, f)

    def xgb_ready(self, asset):
        return (asset in self._xgb_models and self._xgb_models[asset] is not None
                and len(get_closed_trades(asset)) >= self._cfg["bootstrap"])

    def river_ready(self, asset):
        return (RIVER_AVAILABLE and self._river_models.get(asset) is not None
                and self._river_n.get(asset, 0) >= 3)

    def is_ready(self, asset): return self.xgb_ready(asset) or self.river_ready(asset)
    def trade_count(self, asset): return len(get_closed_trades(asset))

    # Hyperparameter rotation for live retrain — same variants as _BacktestML
    _HP_LIVE = [
        {"n_estimators": 120, "max_depth": 4, "learning_rate": 0.08, "subsample": 0.80, "colsample_bytree": 0.80},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.06, "subsample": 0.90, "colsample_bytree": 0.75},
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.10, "subsample": 0.75, "colsample_bytree": 0.85},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.70},
        {"n_estimators": 80,  "max_depth": 3, "learning_rate": 0.12, "subsample": 0.85, "colsample_bytree": 0.80},
        {"n_estimators": 160, "max_depth": 5, "learning_rate": 0.07, "subsample": 0.78, "colsample_bytree": 0.72},
    ]

    def _train_xgb(self, asset, event="RETRAIN"):
        trades = get_closed_trades(asset); X, y = _trades_to_xy(trades)
        if X is None or len(X) < self._cfg["bootstrap"]: return
        try:
            from xgboost import XGBClassifier
            # Rotating HP and prime-spaced seeds — prevent local-optimum lock-in
            rc   = self._retrain_count.get(asset, 0)
            seed = (rc * 997 + 42) % 99991
            hp   = self._HP_LIVE[rc % len(self._HP_LIVE)]
            scaler = StandardScaler(); Xs = scaler.fit_transform(X); cv_acc = 0.5
            if len(X) >= 25:
                splits = min(5, len(X)//8)
                if splits >= 2:
                    scores = []
                    for tr, te in TimeSeriesSplit(n_splits=splits).split(Xs):
                        m = XGBClassifier(**hp, min_child_weight=4,
                            gamma=0.1, reg_alpha=0.15, reg_lambda=1.2,
                            eval_metric="logloss", random_state=seed, verbosity=0)
                        m.fit(Xs[tr], y[tr]); scores.append(float(np.mean(m.predict(Xs[te])==y[te])))
                    cv_acc = float(np.mean(scores))
            model = XGBClassifier(**hp, min_child_weight=4,
                gamma=0.1, reg_alpha=0.15, reg_lambda=1.2,
                eval_metric="logloss", random_state=seed, verbosity=0)
            model.fit(Xs, y)
            self._xgb_models[asset]=model; self._xgb_scalers[asset]=scaler
            self._cv_acc[asset]=cv_acc; self._n_trained[asset]=len(X)
            names=_all_features(); imps=model.feature_importances_
            self._feat_imp[asset]=dict(sorted({names[i]:float(imps[i]) for i in range(min(len(names),len(imps)))}.items(),key=lambda x:x[1],reverse=True))
            self._save_xgb(asset); self._retrain_count[asset] = rc + 1
            nw,nl=int(np.sum(y==1)),int(np.sum(y==0))
            log_ml_retrain(asset,event,len(X),cv_acc,f"{nw}W/{nl}L")
            print(f"[ML-XGB] {asset} #{rc+1} {event}: cv={cv_acc:.2%} hp={hp['max_depth']}d "
                  f"lr={hp['learning_rate']} seed={seed} ({nw}W/{nl}L)")
        except Exception as e: print(f"[ML-XGB] {asset} train error: {e}"); traceback.print_exc()

    def _update_river(self, asset, features, won):
        if not RIVER_AVAILABLE or self._river_models.get(asset) is None: return
        try:
            x = _to_river_dict(features)
            y = 1 if won else 0
            self._river_models[asset].learn_one(x, y)
            self._river_n[asset] = self._river_n.get(asset, 0) + 1
            if self._river_n[asset] >= 3: self._river_ready[asset] = True
            if self._river_n[asset] % 5 == 0: self._save_river(asset)
        except Exception as e: print(f"[ML-River] {asset} update error: {e}")

    def _predict_river(self, asset, features):
        if not self.river_ready(asset): return None
        try:
            x = _to_river_dict(features)
            proba = self._river_models[asset].predict_proba_one(x)
            # River LogisticRegression returns {0: p, 1: p} or {False: p, True: p}
            if proba:
                for k in [1, True]:
                    if k in proba: return float(proba[k])
            return 0.5
        except Exception as e:
            print(f"[ML-River] {asset} predict error: {e}"); return None

    def _predict_xgb(self, asset, features):
        if not self.xgb_ready(asset): return None
        try:
            all_cols = FEATURE_COLS + ENGINEERED
            row = [float(features.get(c,0.0)) for c in all_cols]
            row += [float(features.get("ema_cross",0))*float(features.get("macd_hist",0)),
                    100-float(features.get("stoch_k",50)),
                    50-float(features.get("rsi",50)) if float(features.get("rsi",50))<50 else 0,
                    float(features.get("di_spread",0))*float(features.get("adx",0))/100]
            xs = self._xgb_scalers[asset].transform(np.array([row]))
            proba = self._xgb_models[asset].predict_proba(xs)
            return float(proba[0][1]) if proba.shape[1] >= 2 else None
        except: return None

    def predict(self, asset, features):
        if not features: return 0.5, True
        xgb_conf = self._predict_xgb(asset, features)
        river_conf = self._predict_river(asset, features)
        if xgb_conf is not None and river_conf is not None:
            n = self._n_trained.get(asset, 0)
            xw = min(0.7, 0.4 + n/200)
            conf = xgb_conf * xw + river_conf * (1-xw)
        elif xgb_conf is not None:
            conf = xgb_conf * 0.7 + 0.5 * 0.3 if self._n_trained.get(asset,0) < 30 else xgb_conf
        elif river_conf is not None:
            n = self._river_n.get(asset, 0)
            conf = river_conf * 0.6 + 0.5 * 0.4 if n < 10 else river_conf
        else:
            return 0.5, True
        should = conf >= self._min_conf(asset)
        log_ml_predict(asset, conf, should)
        return conf, should

    def _update_threshold(self, asset, won):
        self._recent[asset].append(1 if won else 0)
        if len(self._recent[asset]) < 8: return
        wr = sum(self._recent[asset]) / len(self._recent[asset])
        t = self._dynamic_thresh[asset]; base = self._cfg["min_conf"]
        if wr > 0.65:   t = max(base-0.05, t-0.02)
        elif wr > 0.55: t = max(base,      t-0.01)
        elif wr < 0.40: t = min(base+0.10, t+0.02)
        elif wr < 0.50: t = min(base+0.08, t+0.01)
        self._dynamic_thresh[asset] = round(t, 3); set_state(f"thresh_{asset}", t)

    def incremental_update(self, asset, features, won):
        self._update_threshold(asset, won)
        self._update_river(asset, features, won)
        self._train_xgb(asset, "INCREMENTAL")

    def retrain_all_if_due(self):
        now = time.time(); cfg = self._cfg
        for asset in ASSETS:
            cnt = self.trade_count(asset)
            should = ((now - self._last_retrain.get(asset,0))/60 >= cfg["retrain_min"] and cnt >= cfg["bootstrap"])
            should = should or (cnt - self._trade_counts.get(asset,0) >= cfg["retrain_n"])
            if should:
                self._last_retrain[asset] = now; self._trade_counts[asset] = cnt
                self._train_xgb(asset, "TIMER_RETRAIN")

    def warmup_from_backtest(self, asset, backtest_trades):
        """
        Learn from backtest history: River online update + XGBoost batch train.
        NO win-rate gate — ML must see losses to learn what NOT to trade.
        Low WR runs are the most useful: they teach the model to filter losers.
        """
        if not backtest_trades: return 0
        n = 0
        all_cols = FEATURE_COLS + ENGINEERED
        X, y = [], []

        wins = sum(1 for t in backtest_trades if t.get("pnl", 0) > 0)
        wr   = wins / len(backtest_trades) if backtest_trades else 0
        print(f"[ML] {asset} warmup: {len(backtest_trades)} trades WR={wr:.1%} (learning regardless)")

        for t in backtest_trades:
            feats = t.get("features") or t.get("features_json")
            pnl   = t.get("pnl")
            if feats is None or pnl is None: continue
            if isinstance(feats, str):
                try: feats = json.loads(feats)
                except: continue
            # River online update — always, wins AND losses
            if RIVER_AVAILABLE: self._update_river(asset, feats, pnl > 0)
            # Collect for XGBoost batch — always
            row = [float(feats.get(c, 0.0)) for c in all_cols]
            row += [
                float(feats.get("ema_cross",0)) * float(feats.get("macd_hist",0)),
                100 - float(feats.get("stoch_k",50)),
                50 - float(feats.get("rsi",50)) if float(feats.get("rsi",50)) < 50 else 0,
                float(feats.get("di_spread",0)) * float(feats.get("adx",0)) / 100,
            ]
            X.append(row); y.append(1 if pnl > 0 else 0); n += 1

        # Train XGBoost — no WR gate, train on everything (need >=8 samples)
        # Hyperparameter rotation prevents local-optimum lock-in across runs
        _HP = [
            {"n_estimators":200,"max_depth":5,"learning_rate":0.05,"subsample":0.80,"colsample_bytree":0.70},
            {"n_estimators":150,"max_depth":4,"learning_rate":0.08,"subsample":0.90,"colsample_bytree":0.80},
            {"n_estimators":300,"max_depth":3,"learning_rate":0.03,"subsample":0.70,"colsample_bytree":0.65},
            {"n_estimators":200,"max_depth":6,"learning_rate":0.04,"subsample":0.75,"colsample_bytree":0.75},
            {"n_estimators":100,"max_depth":4,"learning_rate":0.12,"subsample":0.85,"colsample_bytree":0.85},
            {"n_estimators":250,"max_depth":5,"learning_rate":0.06,"subsample":0.80,"colsample_bytree":0.72},
        ]
        if len(X) >= 8:
            try:
                from xgboost import XGBClassifier
                from sklearn.metrics import accuracy_score
                X_arr, y_arr = np.array(X), np.array(y)
                # Prime-spaced seeds for genuine tree diversity
                rc = self._retrain_count.get(asset, 0)
                seed = (rc * 997 + 42) % 99991
                hp   = _HP[rc % len(_HP)]
                self._retrain_count[asset] = rc + 1

                scaler = StandardScaler()
                Xs = scaler.fit_transform(X_arr)
                split  = max(8, int(len(X_arr) * 0.70))
                X_tr, X_val = Xs[:split], Xs[split:]
                y_tr, y_val = y_arr[:split], y_arr[split:]

                model = XGBClassifier(
                    **hp,
                    min_child_weight=3, gamma=0.10,
                    reg_alpha=0.1, reg_lambda=1.2,
                    eval_metric="logloss", random_state=seed, verbosity=0)
                model.fit(X_tr, y_tr)

                val_acc = float(accuracy_score(y_val, model.predict(X_val))) if len(X_val) >= 5 else float(np.mean(y_arr))
                # Always save — even imperfect models give the next run something to work with
                self._xgb_models[asset]  = model
                self._xgb_scalers[asset] = scaler
                self._n_trained[asset]   = len(X)
                self._cv_acc[asset]      = val_acc
                self._save_xgb(asset)
                print(f"[ML-XGB] {asset} warmup trained {len(X)} trades "
                      f"(WR={wr:.1%} val_acc={val_acc:.1%} seed={seed})")
            except Exception as e:
                print(f"[ML-XGB] {asset} backtest train error: {e}")

        if n > 0: print(f"[ML] {asset} learned {n} trades from backtest (River+XGBoost updated)")
        return n

    def get_accuracy(self, asset):    return self._cv_acc.get(asset, 0.0)
    def get_threshold(self, asset):   return self._dynamic_thresh.get(asset, self._cfg["min_conf"])
    def get_recent_wr(self, asset):
        r = self._recent.get(asset, deque()); return sum(r)/len(r) if r else 0
