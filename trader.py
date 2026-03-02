# trader.py — Paper trading logic, position management.

import json
from datetime import datetime
from database import (insert_trade, close_trade, get_open_trades,
                      update_trade_stop, record_equity, get_state, set_state)
from config import STARTING_BALANCE, ASSETS, TRADE_PARAMS, log_trade_entry, log_trade_exit


class PaperTrader:
    def __init__(self):
        self.balance  = get_state("balance", STARTING_BALANCE)
        self.cooldowns = {}
        self.mode     = "fast"
        self._peaks   = {}
        self._troughs = {}
        self._ml      = None
        self._consec_losses = {}

    def set_mode(self, mode):    self.mode = mode
    def set_ml_model(self, ml):  self._ml = ml

    @property
    def p(self): return TRADE_PARAMS.get(self.mode, TRADE_PARAMS["fast"])

    def _save_balance(self):
        set_state("balance", self.balance); record_equity(self.balance)

    def tick_cooldowns(self):
        for a in list(self.cooldowns):
            if self.cooldowns[a] > 0: self.cooldowns[a] -= 1

    def is_on_cooldown(self, asset): return self.cooldowns.get(asset, 0) > 0

    def calculate_position_size(self, entry, stop, confidence):
        p = self.p; risk = p["risk"]
        if confidence > 0.65:   risk *= min(1.2, 1.0 + (confidence - 0.60) * 0.8)
        elif confidence < 0.50: risk *= 0.85
        qty = (self.balance * risk) / max(abs(entry - stop), 1e-10)
        return min(qty, (self.balance * p["max_pos"]) / entry)

    def enter_trade(self, asset, signal, price, atr, confidence, features):
        if signal == 0: return None
        open_trades = get_open_trades()
        # Allow max_open simultaneous positions in fast mode
        max_open = self.p.get("max_open", 1)
        if len(open_trades) >= max_open: return None
        # Still only 1 trade per asset at a time
        if any(t["asset"] == asset for t in open_trades): return None
        if self.is_on_cooldown(asset): return None
        cl = self._consec_losses.get(asset, 0)
        if cl >= 5:   confidence *= 0.75
        elif cl >= 3: confidence *= 0.90
        p = self.p; direction = "BUY" if signal == 1 else "SELL"
        sl_dist = atr * p["atr_sl"]; tp_dist = sl_dist * p["rr"]
        sl = (price - sl_dist) if signal == 1 else (price + sl_dist)
        tp = (price + tp_dist) if signal == 1 else (price - tp_dist)
        qty = self.calculate_position_size(price, sl, confidence)
        if qty <= 0: return None
        tid = insert_trade(asset, direction, price, sl, tp, qty,
                           datetime.utcnow().isoformat(), confidence, features, self.mode)
        if signal == 1: self._peaks[tid]   = price
        else:           self._troughs[tid] = price
        self.cooldowns[asset] = p["cooldown"]
        log_trade_entry(self.mode, asset, direction, price, sl, tp, qty, confidence, features)
        print(f"[Trader] {'🟢' if signal==1 else '🔴'} {direction} {asset} @{price:.4f} SL={sl:.4f} TP={tp:.4f} conf={confidence:.2%}")
        return {"id":tid,"asset":asset,"direction":direction,"entry_price":price,
                "stop_loss":sl,"take_profit":tp,"quantity":qty,"ml_confidence":confidence}

    def update_open_trades(self, prices, atr_values, ml_model=None):
        closed = []; p = self.p
        for trade in get_open_trades():
            asset = trade["asset"]; price = prices.get(asset)
            if price is None: continue
            entry = trade["entry_price"]; sl = trade["stop_loss"]
            tp = trade["take_profit"]; qty = trade["quantity"]
            tid = trade["id"]; atr = atr_values.get(asset, 0)
            is_long = trade["direction"] == "BUY"
            ep = er = None
            if is_long:
                peak = max(self._peaks.get(tid, entry), price); self._peaks[tid] = peak
                if atr > 0:
                    if peak >= entry + atr * p["atr_sl"] * p["be_rr"] and sl < entry:
                        sl = entry + atr * 0.05; update_trade_stop(tid, sl)
                    trail = peak - atr * p["trail"]
                    if trail > sl: sl = trail; update_trade_stop(tid, sl)
                if price <= sl: ep, er = sl, "SL"
                elif price >= tp: ep, er = tp, "TP"
            else:
                trough = min(self._troughs.get(tid, entry), price); self._troughs[tid] = trough
                if atr > 0:
                    if trough <= entry - atr * p["atr_sl"] * p["be_rr"] and sl > entry:
                        sl = entry - atr * 0.05; update_trade_stop(tid, sl)
                    trail = trough + atr * p["trail"]
                    if trail < sl: sl = trail; update_trade_stop(tid, sl)
                if price >= sl: ep, er = sl, "SL"
                elif price <= tp: ep, er = tp, "TP"
            if ep is not None:
                pnl = ((ep - entry) if is_long else (entry - ep)) * qty
                pnl_pct = pnl / (entry * qty) * 100
                self.balance += pnl; self._save_balance()
                close_trade(tid, ep, er, pnl, pnl_pct)
                self._peaks.pop(tid, None); self._troughs.pop(tid, None)
                if ml_model:
                    try: feats = json.loads(trade.get("features_json","{}"))
                    except: feats = {}
                    ml_model.incremental_update(asset, feats, pnl > 0)
                self._consec_losses[asset] = 0 if pnl > 0 else self._consec_losses.get(asset, 0) + 1
                log_trade_exit(self.mode, asset, trade["direction"], entry, ep, er, pnl, pnl_pct)
                print(f"[Trader] {'✅' if pnl>0 else '❌'} EXIT {asset} @{ep:.4f} {er} PnL={pnl:+.4f} ({pnl_pct:+.2f}%)")
                closed.append({**trade, "exit_price":ep, "exit_reason":er, "pnl":pnl, "pnl_pct":pnl_pct})
        return closed

    def get_portfolio_value(self, prices):
        total = self.balance
        for t in get_open_trades():
            p = prices.get(t["asset"], t["entry_price"])
            total += ((p - t["entry_price"]) if t["direction"]=="BUY" else (t["entry_price"] - p)) * t["quantity"]
        return total
