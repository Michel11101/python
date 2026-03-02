# main_window.py — v18. Flat imports, Start/Stop toggle, default STOPPED.

from PyQt6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QStatusBar, QLabel, QTabWidget, QComboBox, QPushButton)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from chart_widget import ChartWidget
from stats_widget import StatsWidget
from backtest_widget import BacktestWidget
from data_fetcher import fetch_all_data, fetch_current_price, check_api_connection, set_test_mode
from signals import prepare_tf_data, evaluate_signal
from trader import PaperTrader
from ml_model import MLModel
from database import (initialize_db, get_equity_curve, get_open_trades,
                      compute_all_stats, get_recent_trades)
from config import (APP_TITLE, REFRESH_MS, ASSETS, TIMEFRAMES, LIVE_MODE, MODE_TIMEFRAMES,
    COLOR_BG, COLOR_PANEL, COLOR_TEXT, COLOR_SUBTEXT,
    COLOR_GREEN, COLOR_RED, COLOR_ACCENT, COLOR_YELLOW, COLOR_ORANGE)

MODE_DESC = {
    "fast":     "⚡ Fast — 1m/3m entries, wider stops, RR 1.5",
    "balanced": "⏳ Balanced — 5m/15m confluence, RR 2.2",
}
ATR_TF   = {"fast": "1m", "balanced": "5m"}
CHART_TF = {"fast": "1m", "balanced": "5m"}


class DataWorker(QThread):
    finished = pyqtSignal(dict, dict, dict, dict, bool)
    error    = pyqtSignal(str)
    def __init__(self, mode="fast", river_n=0): super().__init__(); self.mode = mode; self.river_n = river_n
    def run(self):
        try:
            tfs = list(MODE_TIMEFRAMES.get(self.mode, TIMEFRAMES))
            if "1h" not in tfs: tfs.append("1h")
            raw = fetch_all_data(timeframes=tfs)
            tf_data, signals, prices = {}, {}, {}
            for a in ASSETS:
                tf_data[a] = prepare_tf_data(raw, a, mode=self.mode)
                signals[a] = evaluate_signal(tf_data[a], mode=self.mode, river_n=self.river_n)
                prices[a]  = fetch_current_price(a)
            self.finished.emit(raw, tf_data, signals, prices, check_api_connection())
        except Exception as e: self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 850); self.setMinimumSize(1000, 650)
        self.setStyleSheet(f"QMainWindow{{background:{COLOR_BG};}} QWidget{{background:{COLOR_BG};color:{COLOR_TEXT};font-family:'Segoe UI',sans-serif;}}")
        initialize_db()
        self.trader = PaperTrader(); self.ml = MLModel()
        self.trader.set_ml_model(self.ml)
        self.mode = LIVE_MODE
        self.trader.set_mode(self.mode); self.ml.set_mode(self.mode)
        self.tf_data={a:{} for a in ASSETS}; self.signals={a:{} for a in ASSETS}
        self.prices={a:0.0 for a in ASSETS}; self.sig_hist={a:[] for a in ASSETS}
        self.worker=None; self._api_ok=False; self.trading_active=False
        self._build_ui(); self._build_statusbar()
        self.timer = QTimer(self); self.timer.timeout.connect(self._refresh)
        self.timer.start(REFRESH_MS.get(self.mode, 2000))
        set_test_mode(True); self._refresh()

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(0,0,0,0); root.setSpacing(0)
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"QTabWidget::pane{{border:none;background:{COLOR_BG};}}"
            f"QTabBar::tab{{background:{COLOR_PANEL};color:{COLOR_SUBTEXT};padding:8px 28px;font-size:13px;font-weight:bold;border:none;border-bottom:2px solid transparent;}}"
            f"QTabBar::tab:selected{{background:{COLOR_BG};color:{COLOR_ACCENT};border-bottom:2px solid {COLOR_ACCENT};}}")
        live = QWidget(); lo = QVBoxLayout(live); lo.setContentsMargins(8,4,8,4); lo.setSpacing(4)
        # Top bar
        mb = QHBoxLayout(); mb.setSpacing(8)
        self.btn_toggle = QPushButton("▶  START TRADING")
        self.btn_toggle.setCheckable(True); self.btn_toggle.setChecked(False)
        self.btn_toggle.clicked.connect(self._on_toggle); self._style_toggle(False)
        mb.addWidget(self.btn_toggle); mb.addSpacing(12)
        lbl = QLabel("Mode:"); lbl.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:12px;font-weight:bold;")
        self.mode_combo = QComboBox(); self.mode_combo.addItems(["fast","balanced"]); self.mode_combo.setCurrentText(self.mode)
        self.mode_combo.setStyleSheet(f"QComboBox{{background:{COLOR_ACCENT};color:white;border:none;border-radius:4px;padding:4px 12px;font-size:12px;font-weight:bold;min-width:100px;}}")
        self.mode_combo.currentTextChanged.connect(self._on_mode)
        self.mode_lbl = QLabel(MODE_DESC.get(self.mode,"")); self.mode_lbl.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")
        mb.addWidget(lbl); mb.addWidget(self.mode_combo); mb.addSpacing(12); mb.addWidget(self.mode_lbl); mb.addStretch()
        lo.addLayout(mb)
        sp = QSplitter(Qt.Orientation.Horizontal); sp.setHandleWidth(2)
        self.chart = ChartWidget(); self.stats = StatsWidget()
        sp.addWidget(self.chart); sp.addWidget(self.stats)
        sp.setSizes([900,480]); sp.setStretchFactor(0,2); sp.setStretchFactor(1,1)
        lo.addWidget(sp)
        self.bt_widget = BacktestWidget(ml_model=self.ml)
        self.bt_widget.backtest_completed.connect(self._on_backtest_warmup)
        self.bt_widget.ml_learned.connect(self._on_ml_learned)
        self.tabs.addTab(live, "📈  Live Trading"); self.tabs.addTab(self.bt_widget, "🔬  Backtest")
        root.addWidget(self.tabs)

    def _build_statusbar(self):
        sb = QStatusBar()
        sb.setStyleSheet(f"QStatusBar{{background:{COLOR_PANEL};color:{COLOR_SUBTEXT};font-size:11px;border-top:1px solid #3a3a5c;}}")
        self.setStatusBar(sb)
        def _sl(t="—"): l=QLabel(t); l.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;padding:0 8px;"); return l
        self.s_status=_sl("🔴 STOPPED"); self.s_api=_sl("API: ...")
        self.s_time=_sl(); self.s_regime=_sl()
        self.s_ml_btc=_sl(); self.s_ml_eth=_sl(); self.s_ml_sol=_sl()
        self.s_mode=_sl(); self.s_bal=_sl(); self.s_open=_sl()
        for w in [self.s_status,self.s_api,self.s_time,self.s_regime,
                  self.s_ml_btc,self.s_ml_eth,self.s_ml_sol,self.s_mode,self.s_bal,self.s_open]:
            sb.addPermanentWidget(w)

    def _style_toggle(self, active):
        if active:
            self.btn_toggle.setText("⏹  STOP TRADING")
            self.btn_toggle.setStyleSheet(f"QPushButton{{background:{COLOR_RED};color:white;border:none;border-radius:4px;padding:6px 18px;font-size:13px;font-weight:bold;}} QPushButton:hover{{background:#cc2200;}}")
        else:
            self.btn_toggle.setText("▶  START TRADING")
            self.btn_toggle.setStyleSheet(f"QPushButton{{background:{COLOR_GREEN};color:white;border:none;border-radius:4px;padding:6px 18px;font-size:13px;font-weight:bold;}} QPushButton:hover{{background:#00aa44;}}")

    def _on_toggle(self, checked):
        self.trading_active = checked; self._style_toggle(checked)
        icon = "🟢" if checked else "🔴"; state = "ACTIVE" if checked else "STOPPED"
        self.s_status.setText(f"{icon} {state}")
        self.s_status.setStyleSheet(f"color:{COLOR_GREEN if checked else COLOR_RED};font-size:11px;padding:0 8px;font-weight:bold;")
        print(f"[Trader] Trading {'STARTED' if checked else 'STOPPED'}")

    def _on_mode(self, mode):
        self.mode=mode; self.trader.set_mode(mode); self.ml.set_mode(mode)
        self.mode_lbl.setText(MODE_DESC.get(mode,"")); self.timer.start(REFRESH_MS.get(mode,2000))

    def _on_backtest_warmup(self, asset, trades):
        # backtest_widget already calls warmup internally — this is a no-op to avoid double-learning
        pass

    def _on_ml_learned(self, asset, n_trades):
        print(f"[MW] ML learned {n_trades} trades from backtest ({asset}) — models updated")
        # Refresh the ML badge on the backtest tab
        self.bt_widget.refresh_ml_badge()
        # Update status bar immediately
        self._update_statusbar(self._api_ok)

    def _refresh(self):
        if self.worker and self.worker.isRunning(): return
        self.ml.retrain_all_if_due(); self.trader.tick_cooldowns()
        river_n = sum(self.ml._river_n.get(a, 0) for a in ASSETS)
        self.worker = DataWorker(mode=self.mode, river_n=river_n)
        self.worker.finished.connect(self._on_data); self.worker.error.connect(self._on_err); self.worker.start()

    def _on_err(self, msg):
        print(f"[MW] Error: {msg}"); self.s_api.setText("API: ERROR")
        self.s_api.setStyleSheet(f"color:{COLOR_RED};font-size:11px;padding:0 8px;")

    def _on_data(self, raw, tf_data, signals, prices, api_ok):
        self.tf_data=tf_data; self.signals=signals; self.prices=prices; self._api_ok=api_ok
        atf=ATR_TF.get(self.mode,"1m"); atr_vals={}
        for a in ASSETS:
            df=tf_data.get(a,{}).get(atf)
            if df is None or df.empty or "atr" not in df.columns:
                for fb in ["1m","3m","5m","15m","1h"]:
                    df=tf_data.get(a,{}).get(fb)
                    if df is not None and not df.empty and "atr" in df.columns: break
            if df is not None and not df.empty and "atr" in df.columns:
                atr_vals[a]=float(df.iloc[-1]["atr"])
        self.trader.update_open_trades(self.prices, atr_vals, self.ml)
        if self.trading_active:
            ctf=CHART_TF.get(self.mode,"1m")
            for a in ASSETS:
                sig=signals.get(a,{}); sv=sig.get("signal",0); feats=sig.get("features",{})
                if sv != 0:
                    conf,ok=self.ml.predict(a,feats)
                    if ok and self.prices[a]>0 and atr_vals.get(a,0)>0:
                        t=self.trader.enter_trade(a,sv,self.prices[a],atr_vals[a],conf,feats)
                        if t:
                            dfc=tf_data.get(a,{}).get(ctf); n=len(dfc) if dfc is not None else 0
                            self.sig_hist[a].append((n-1,sv)); self.sig_hist[a]=self.sig_hist[a][-50:]
        ca=self.chart.current_asset
        self.chart.update_chart(self.tf_data.get(ca,{}), self.sig_hist.get(ca,[]), self.prices.get(ca,0))
        self.chart.update_equity_curve(get_equity_curve())
        self.stats.update_stats(compute_all_stats())
        self.stats.update_ml_stats(self.ml, {a:self.ml.trade_count(a) for a in ASSETS})
        self.stats.update_trade_log(get_recent_trades(50))
        self._update_statusbar(api_ok)

    def _update_statusbar(self, api_ok):
        from datetime import datetime
        self.s_api.setText(f"API: {'Connected' if api_ok else 'Offline'}")
        self.s_api.setStyleSheet(f"color:{COLOR_GREEN if api_ok else COLOR_RED};font-size:11px;padding:0 8px;")
        self.s_time.setText(f"Last: {datetime.utcnow().strftime('%H:%M:%S UTC')}")
        df_btc=self.tf_data.get("BTCUSDT",{}).get("1h")
        if df_btc is not None and not df_btc.empty and "adx" in df_btc.columns:
            adx=float(df_btc.iloc[-1]["adx"]); tr=bool(df_btc.iloc[-1]["trending"])
            self.s_regime.setText(f"{'Trending' if tr else 'Ranging'} (ADX {adx:.0f})")
            self.s_regime.setStyleSheet(f"color:{COLOR_GREEN if tr else COLOR_YELLOW};font-size:11px;padding:0 8px;")
        for a,lbl in [("BTCUSDT",self.s_ml_btc),("ETHUSDT",self.s_ml_eth),("SOLUSDT",self.s_ml_sol)]:
            short=a[:3]; xr=self.ml.xgb_ready(a); rr=self.ml.river_ready(a); rn=self.ml._river_n.get(a,0)
            if xr and rr:
                acc=self.ml.get_accuracy(a); rwr=self.ml.get_recent_wr(a)
                lbl.setText(f"{short}: XGB+R {acc:.0%} wr={rwr:.0%}")
                lbl.setStyleSheet(f"color:{COLOR_GREEN if rwr>=0.50 else COLOR_YELLOW};font-size:11px;padding:0 8px;")
            elif rr:
                lbl.setText(f"{short}: River({rn}) wr={self.ml.get_recent_wr(a):.0%}")
                lbl.setStyleSheet(f"color:{COLOR_YELLOW};font-size:11px;padding:0 8px;")
            elif xr:
                lbl.setText(f"{short}: XGB {self.ml.get_accuracy(a):.0%}")
                lbl.setStyleSheet(f"color:{COLOR_YELLOW};font-size:11px;padding:0 8px;")
            else:
                lbl.setText(f"{short}: boot {self.ml.trade_count(a)}t R={rn}")
                lbl.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;padding:0 8px;")
        mc=COLOR_ORANGE if self.mode=="fast" else COLOR_ACCENT
        self.s_mode.setText(f"Mode: {self.mode.upper()}")
        self.s_mode.setStyleSheet(f"color:{mc};font-size:11px;padding:0 8px;")
        self.s_bal.setText(f"Portfolio: ${self.trader.get_portfolio_value(self.prices):,.2f}")
        self.s_open.setText(f"Open: {len(get_open_trades())}")
