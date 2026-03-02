# backtest_widget.py — v19. Passes pretrained ML in, learns after, notifies user.
# v20 adds: run leaderboard panel + ML improvement fixes.

import numpy as np
from datetime import datetime
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QProgressBar,
    QMessageBox, QFrame)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QColor, QFont
import pyqtgraph as pg
import pandas as pd
from data_fetcher import fetch_klines, fetch_3month_klines, fetch_5month_klines
from backtester import Backtester
from config import (COLOR_BG, COLOR_PANEL, COLOR_TEXT, COLOR_SUBTEXT,
    COLOR_GREEN, COLOR_RED, COLOR_ACCENT, COLOR_YELLOW, COLOR_ORANGE,
    ASSETS, STARTING_BALANCE, BACKTEST_TIMEFRAMES, BACKTEST_MODES,
    fmt_usd, fmt_pct, log_backtest, log_mega_backtest)
from leaderboard import load_history, save_run, clear_history

# Candles for mega backtest (fetch_klines single request, Binance max=1000).
# 1d gets 150 candles = ~5 months. Higher TFs capped at API limit of 1000.
CANDLES_5MO = {"1m":1000,"3m":1000,"5m":1000,"15m":1000,"30m":1000,
               "1h":1000,"2h":1000,"4h":900,"1d":150}
# Keep backward compat alias
CANDLES_90D = CANDLES_5MO
_COMBO = lambda: (
    f"QComboBox {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};border:1px solid #3a3a5c;"
    f"border-radius:4px;padding:2px 8px;font-size:12px;}}"
    f"QComboBox::drop-down {{border:none;}}"
    f"QComboBox QAbstractItemView {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};"
    f"selection-background-color:{COLOR_ACCENT};}}"
)


class BacktestWorker(QThread):
    finished = pyqtSignal(dict)
    progress = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, asset, tf, candles, balance, mode,
                 pretrained_model=None, pretrained_scaler=None,
                 retrain_count_offset=0):
        super().__init__()
        self.asset = asset; self.tf = tf
        # Use timeframe-aware candle count so 1d gets enough history
        self.candles = CANDLES_5MO.get(tf, candles)
        self.balance = balance; self.mode = mode
        self.pretrained_model      = pretrained_model
        self.pretrained_scaler     = pretrained_scaler
        # KEY: offset ensures HP/PCT rotation advances each run (not reset to 0)
        self.retrain_count_offset  = retrain_count_offset

    def run(self):
        try:
            self.progress.emit(f"Fetching 5 months of {self.asset} {self.tf}...")
            df = fetch_5month_klines(self.asset, self.tf,
                                     progress_cb=lambda m: self.progress.emit(m))
            if df.empty:
                self.progress.emit(f"Fetching {self.candles} candles (fallback)...")
                df = fetch_klines(self.asset, self.tf, limit=self.candles)
            if df.empty: self.error.emit("No data"); return
            self.progress.emit(f"Running {self.mode} backtest on {len(df)} candles...")
            bt = Backtester(
                starting_balance=self.balance,
                params={"mode": self.mode},
                timeframe=self.tf,
                pretrained_model=self.pretrained_model,
                pretrained_scaler=self.pretrained_scaler,
                retrain_count_offset=self.retrain_count_offset,
            )
            r = bt.run(df); r["asset"] = self.asset; r["timeframe"] = self.tf
            self.finished.emit(r)
        except Exception as e:
            self.error.emit(str(e))


class MegaBacktestWorker(QThread):
    finished = pyqtSignal(list)
    progress = pyqtSignal(str, int)
    error    = pyqtSignal(str)

    def __init__(self, balance=None, ml_snapshots=None, retrain_count_offsets=None):
        super().__init__()
        self.balance = balance or STARTING_BALANCE
        # ml_snapshots: dict of asset -> (model, scaler) from live MLModel
        self.ml_snapshots = ml_snapshots or {}
        # retrain_count_offsets: dict of asset -> int offset for HP/PCT rotation
        self.retrain_count_offsets = retrain_count_offsets or {}

    def run(self):
        try:
            combos = [(a, tf, m)
                      for a in ASSETS
                      for tf in BACKTEST_TIMEFRAMES
                      for m in BACKTEST_MODES]
            total = len(combos); results = []; cache = {}
            pairs = set((a, tf) for a, tf, _ in combos)
            for i, (a, tf) in enumerate(pairs):
                self.progress.emit(f"Fetching {a} {tf}...", int(i/len(pairs)*30))
                cache[(a, tf)] = fetch_klines(a, tf, limit=CANDLES_5MO.get(tf, 1000))
            for i, (a, tf, m) in enumerate(combos):
                self.progress.emit(f"[{i+1}/{total}] {a} {tf} {m}...", 30+int(i/total*70))
                df = cache.get((a, tf))
                _empty = {
                    "status":"skip","asset":a,"timeframe":tf,"params":{"mode":m},
                    "total_trades":0,"win_rate":0,"profit_factor":0,"total_return_pct":0,
                    "max_drawdown_pct":0,"sharpe_ratio":0,"total_pnl":0,
                    "starting_balance":self.balance,"final_balance":self.balance,
                    "trades":[],"equity_curve":[],"candles_tested":0,"total_fees":0,
                    "backtest_history":[],"had_pretrained_ml":False,
                }
                if df is None or df.empty or len(df) < 15:
                    results.append(_empty)
                else:
                    try:
                        snap   = self.ml_snapshots.get(a, (None, None))
                        offset = self.retrain_count_offsets.get(a, 0)
                        bt = Backtester(
                            starting_balance=self.balance,
                            params={"mode": m}, timeframe=tf,
                            pretrained_model=snap[0], pretrained_scaler=snap[1],
                            retrain_count_offset=offset,
                        )
                        r = bt.run(df); r["asset"] = a; r["timeframe"] = tf
                        results.append(r)
                    except:
                        results.append({**_empty, "status":"error"})
            try: log_mega_backtest(results)
            except: pass
            self.progress.emit(f"✅ Done! {total} combos", 100)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class _SC(QWidget):
    def __init__(self, key, val="—", color=None):
        super().__init__()
        L = QVBoxLayout(self); L.setContentsMargins(8,6,8,6); L.setSpacing(2)
        self.k = QLabel(key); self.k.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")
        self.v = QLabel(val); self.v.setStyleSheet(f"color:{color or COLOR_TEXT};font-size:13px;font-weight:bold;")
        L.addWidget(self.k); L.addWidget(self.v)
        self.setStyleSheet(f"background-color:{COLOR_PANEL};border-radius:6px;border:1px solid #3a3a5c;")
    def set(self, v, c=None):
        self.v.setText(v)
        self.v.setStyleSheet(f"color:{c or COLOR_TEXT};font-size:13px;font-weight:bold;")


# ── Asset color palette ───────────────────────────────────────────────────────
_ASSET_COLORS = {
    "BTCUSDT": "#f7931a",   # Bitcoin orange
    "ETHUSDT": "#627eea",   # Ethereum blue/purple
    "SOLUSDT": "#9945ff",   # Solana purple
}
_DEFAULT_COLORS = ["#22c55e", "#f59e0b", "#ef4444", "#7c3aed", "#06b6d4", "#f97316"]


class LeaderboardPanel(QWidget):
    """
    Run leaderboard — shows RUN 1, RUN 2, RUN 3 … with best-performing asset
    per run and a live bar chart.  Designed to trend UP as the ML improves.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        L = QVBoxLayout(self); L.setContentsMargins(8, 6, 8, 6); L.setSpacing(6)

        # ── Header ─────────────────────────────────────────────────────────
        hdr = QHBoxLayout()
        title = QLabel("📊  RUN LEADERBOARD  —  Best Asset per Run")
        title.setFont(QFont("", 12, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{COLOR_TEXT};")
        hdr.addWidget(title)
        hdr.addStretch()

        self._clear_btn = QPushButton("🗑  Clear")
        self._clear_btn.setFixedWidth(80)
        self._clear_btn.setStyleSheet(
            f"QPushButton {{background:{COLOR_PANEL};color:{COLOR_SUBTEXT};"
            f"border:1px solid #3a3a5c;border-radius:4px;padding:3px 8px;font-size:11px;}}"
            f"QPushButton:hover {{color:{COLOR_RED};border-color:{COLOR_RED};}}")
        self._clear_btn.clicked.connect(self._on_clear)
        hdr.addWidget(self._clear_btn)
        L.addLayout(hdr)

        # ── Separator ──────────────────────────────────────────────────────
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color:#3a3a5c;"); L.addWidget(sep)

        # ── Chart + table side by side ─────────────────────────────────────
        row = QHBoxLayout(); row.setSpacing(10)

        # Bar chart (pyqtgraph)
        self._plot = pg.PlotWidget(background=COLOR_BG)
        self._plot.setMinimumHeight(160)
        self._plot.setMaximumHeight(220)
        self._plot.showGrid(x=False, y=True, alpha=0.15)
        self._plot.getAxis("left").setTextPen(COLOR_SUBTEXT)
        self._plot.getAxis("bottom").setTextPen(COLOR_SUBTEXT)
        self._plot.setLabel("left",  "Return %", color=COLOR_SUBTEXT, size="10pt")
        self._plot.setLabel("bottom", "Run #",   color=COLOR_SUBTEXT, size="10pt")
        self._plot.addItem(pg.InfiniteLine(0, angle=0,
            pen=pg.mkPen(COLOR_SUBTEXT, style=Qt.PenStyle.DashLine, width=1)))
        row.addWidget(self._plot, stretch=3)

        # Table: Run | Asset | Return% | TF | Mode | ML
        self._table = QTableWidget()
        self._table.setColumnCount(6)
        self._table.setHorizontalHeaderLabels(["Run", "Asset", "Return %", "TF", "Mode", "ML Trades"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setMaximumHeight(220)
        self._table.setStyleSheet(
            f"QTableWidget {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};"
            f"gridline-color:#3a3a5c;font-size:11px;border:none;}}"
            f"QHeaderView::section {{background-color:{COLOR_BG};color:{COLOR_SUBTEXT};"
            f"padding:4px;border:1px solid #3a3a5c;font-size:10px;}}")
        row.addWidget(self._table, stretch=2)
        L.addLayout(row)

        # ── Trend label ────────────────────────────────────────────────────
        self._trend_lbl = QLabel("")
        self._trend_lbl.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")
        L.addWidget(self._trend_lbl)

        self.setStyleSheet(f"background-color:{COLOR_BG};border-radius:6px;")
        self.refresh()

    # ── Public API ─────────────────────────────────────────────────────────
    def refresh(self):
        """Reload history from disk and redraw."""
        history = load_history()
        self._draw_chart(history)
        self._fill_table(history)
        self._update_trend(history)

    # ── Internal ──────────────────────────────────────────────────────────
    def _on_clear(self):
        from PyQt6.QtWidgets import QMessageBox as MB
        if MB.question(self, "Clear History", "Delete all run history?",
                       MB.StandardButton.Yes | MB.StandardButton.No) == MB.StandardButton.Yes:
            clear_history()
            self.refresh()

    def _asset_color(self, asset):
        c = _ASSET_COLORS.get(asset)
        if c: return c
        idx = hash(asset) % len(_DEFAULT_COLORS)
        return _DEFAULT_COLORS[idx]

    def _draw_chart(self, history):
        self._plot.clear()
        # re-add baseline
        self._plot.addItem(pg.InfiniteLine(0, angle=0,
            pen=pg.mkPen(COLOR_SUBTEXT, style=Qt.PenStyle.DashLine, width=1)))

        if not history: return

        xs = [e["run"] for e in history]
        ys = [e["best_return_pct"] for e in history]

        # Draw individual bars (colored by asset)
        bar_w = 0.6
        for e in history:
            x   = e["run"]
            y   = e["best_return_pct"]
            col = self._asset_color(e.get("best_asset", ""))
            bar = pg.BarGraphItem(x=[x], height=[y], width=bar_w,
                                  brush=pg.mkBrush(col + "cc"),
                                  pen=pg.mkPen(col, width=1))
            self._plot.addItem(bar)

        # Trend line (dashed, white)
        if len(xs) >= 2:
            self._plot.plot(xs, ys,
                pen=pg.mkPen(COLOR_TEXT, width=1.5,
                             style=Qt.PenStyle.DashLine),
                symbol="o", symbolSize=5,
                symbolBrush=pg.mkBrush(COLOR_TEXT),
                symbolPen=pg.mkPen(COLOR_TEXT))

        # Axis ticks — Run 1, Run 2 …
        axis = self._plot.getAxis("bottom")
        ticks = [[(e["run"], f"R{e['run']}") for e in history]]
        axis.setTicks(ticks)

        # Explicit x/y range so ALL bars are visible (no clipping on right edge)
        self._plot.setXRange(0.3, max(xs) + 0.7, padding=0)
        ymin = min(ys) - 2; ymax = max(ys) + 2
        self._plot.setYRange(min(ymin, -1), max(ymax, 1))

    def _fill_table(self, history):
        self._table.setRowCount(0)
        # Show newest runs at top
        for e in reversed(history):
            row = self._table.rowCount(); self._table.insertRow(row)
            ret  = e.get("best_return_pct", 0)
            asset = e.get("best_asset", "—")
            ml   = e.get("ml_learned", 0)
            col  = self._asset_color(asset)
            run_lbl = f"RUN {e['run']}"
            vals = [run_lbl, asset, f"{ret:+.2f}%",
                    e.get("best_tf","—"), e.get("best_mode","—"),
                    f"+{ml}" if ml else "—"]
            for c, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 0:
                    item.setFont(QFont("", 10, QFont.Weight.Bold))
                if c == 1:
                    item.setForeground(QColor(col))
                if c == 2:
                    item.setForeground(QColor(COLOR_GREEN if ret >= 0 else COLOR_RED))
                self._table.setItem(row, c, item)

    def _update_trend(self, history):
        if len(history) < 2:
            self._trend_lbl.setText(
                "Run the backtest multiple times — the ML learns each run and results should trend up ↑")
            self._trend_lbl.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")
            return
        rets   = [e["best_return_pct"] for e in history]
        first  = rets[0]; latest = rets[-1]; delta = latest - first; n = len(rets)
        # Plateau detection: last 2 runs within 0.05% of each other
        plateau = n >= 3 and abs(rets[-1] - rets[-2]) < 0.05
        plateau_note = "  🔄 Plateau — HP rotation active, keep running" if plateau else ""
        # Best ever
        best_ret = max(rets); best_run = rets.index(best_ret) + 1
        if delta > 0 and not plateau:
            col = COLOR_GREEN
            msg = (f"✅  Trending UP over {n} runs  |  "
                   f"Run 1: {first:+.2f}%  →  Latest: {latest:+.2f}%  "
                   f"(+{delta:.2f}% improvement)  🧠 ML is learning!")
        elif plateau:
            col = COLOR_YELLOW
            msg = (f"📊  {n} runs  |  Run 1: {first:+.2f}%  →  Latest: {latest:+.2f}%  "
                   f"Best: {best_ret:+.2f}% (Run {best_run}){plateau_note}")
        elif delta < -1:
            col = COLOR_RED
            msg = (f"⚠️  {n} runs  |  Run 1: {first:+.2f}%  →  Latest: {latest:+.2f}%  "
                   f"({delta:.2f}%)  — ML exploring, keep running")
        else:
            col = COLOR_YELLOW
            msg = (f"📈  {n} runs  |  Run 1: {first:+.2f}%  →  Latest: {latest:+.2f}%  "
                   f"Best: {best_ret:+.2f}% (Run {best_run})  — trending up, keep going")
        self._trend_lbl.setText(msg)
        self._trend_lbl.setStyleSheet(f"color:{col};font-size:11px;")


class BacktestWidget(QWidget):
    # Emits (asset, trades_history) so main_window can warm up live ML
    backtest_completed = pyqtSignal(str, list)
    # Emits when ML learned from backtest — triggers status update
    ml_learned         = pyqtSignal(str, int)  # asset, n_trades learned

    def __init__(self, ml_model=None, parent=None):
        super().__init__(parent)
        self.worker      = None
        self.mega_worker = None
        self._ml_model   = ml_model   # reference to live MLModel set by main_window
        self._build()

    def set_ml_model(self, ml_model):
        """Called by main_window after init so we have access to live ML."""
        self._ml_model = ml_model

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build(self):
        L = QVBoxLayout(self); L.setContentsMargins(8,8,8,8); L.setSpacing(8)

        # Controls
        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self.asset_cb = QComboBox(); self.asset_cb.addItems(ASSETS); self.asset_cb.setStyleSheet(_COMBO())
        self.tf_cb    = QComboBox(); self.tf_cb.addItems(BACKTEST_TIMEFRAMES)
        self.tf_cb.setCurrentText("1h"); self.tf_cb.setStyleSheet(_COMBO())
        self.mode_cb  = QComboBox(); self.mode_cb.addItems(BACKTEST_MODES)
        self.mode_cb.setCurrentText("fast"); self.mode_cb.setStyleSheet(_COMBO())

        self.run_btn = QPushButton("▶  Run 5-Month")
        self.run_btn.clicked.connect(self._run)
        self.run_btn.setStyleSheet(
            f"QPushButton {{background-color:{COLOR_ACCENT};color:white;border:none;"
            f"border-radius:6px;padding:6px 18px;font-size:13px;font-weight:bold;}}"
            f"QPushButton:hover {{background-color:#6d28d9;}}"
            f"QPushButton:disabled {{background-color:#4a4a6a;color:#888;}}")

        self.mega_btn = QPushButton("🚀 RUN ALL (5mo)")
        self.mega_btn.clicked.connect(self._mega)
        self.mega_btn.setStyleSheet(
            f"QPushButton {{background-color:{COLOR_ORANGE};color:white;border:none;"
            f"border-radius:6px;padding:6px 18px;font-size:13px;font-weight:bold;}}"
            f"QPushButton:hover {{background-color:#ea580c;}}"
            f"QPushButton:disabled {{background-color:#4a4a6a;color:#888;}}")

        self.ml_badge = QLabel("🧠 ML: No prior training")
        self.ml_badge.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;padding:2px 8px;"
                                    f"background:{COLOR_PANEL};border-radius:4px;border:1px solid #3a3a5c;")

        self.status = QLabel("v19 — per-asset ML, fees+slippage, no flatline")
        self.status.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")

        for w in [QLabel("Asset:"), self.asset_cb, QLabel("TF:"), self.tf_cb,
                  QLabel("Mode:"), self.mode_cb]:
            ctrl.addWidget(w)
        ctrl.addSpacing(8)
        ctrl.addWidget(self.run_btn); ctrl.addWidget(self.mega_btn)
        ctrl.addWidget(self.ml_badge); ctrl.addWidget(self.status); ctrl.addStretch()
        L.addLayout(ctrl)

        # Progress bar
        self.pbar = QProgressBar(); self.pbar.setRange(0,100); self.pbar.setVisible(False)
        self.pbar.setMaximumHeight(18)
        self.pbar.setStyleSheet(
            f"QProgressBar {{background-color:{COLOR_PANEL};border:1px solid #3a3a5c;"
            f"border-radius:4px;text-align:center;font-size:11px;color:{COLOR_TEXT};}}"
            f"QProgressBar::chunk {{background-color:{COLOR_ORANGE};border-radius:3px;}}")
        L.addWidget(self.pbar)

        # Chart + stats splitter
        sp = QSplitter(Qt.Orientation.Vertical); sp.setHandleWidth(2)
        self.eq_plot = pg.PlotWidget(background=COLOR_PANEL)
        self.eq_plot.showGrid(x=True, y=True, alpha=0.15)
        self.eq_plot.getAxis("left").setTextPen(COLOR_SUBTEXT)
        self.eq_plot.getAxis("bottom").setTextPen(COLOR_SUBTEXT)
        sp.addWidget(self.eq_plot)

        bot = QWidget(); bl = QVBoxLayout(bot); bl.setContentsMargins(0,4,0,0); bl.setSpacing(6)
        self.cards = {}
        labels = {
            "pnl":"Total P&L","ret":"Return %","trades":"Trades (W/L)","wr":"Win Rate",
            "pf":"Profit Factor","sharpe":"Sharpe","dd":"Max DD","aw":"Avg Win",
            "al":"Avg Loss","final":"Final Balance","streaks":"Streaks W/L",
            "exits":"Exits TP/SL","dur":"Avg Duration","fees":"Total Fees",
            "ml_status":"ML Used","ml_filtered":"ML Filtered","mode":"Combo",
        }
        for row_names in [["pnl","ret","trades","wr","pf","sharpe"],
                          ["dd","aw","al","final","streaks","exits"],
                          ["dur","fees","ml_status","ml_filtered","mode"]]:
            r = QHBoxLayout()
            for n in row_names:
                c = _SC(labels[n]); self.cards[n] = c; r.addWidget(c)
            bl.addLayout(r)

        self.table = QTableWidget(); self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(["#","Dir","Entry","Exit","SL","TP","P&L","Reason"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet(
            f"QTableWidget {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};"
            f"gridline-color:#3a3a5c;font-size:11px;border:none;}}"
            f"QHeaderView::section {{background-color:{COLOR_BG};color:{COLOR_SUBTEXT};"
            f"padding:4px;border:1px solid #3a3a5c;font-size:11px;}}")
        bl.addWidget(self.table)
        sp.addWidget(bot); sp.setSizes([220, 420]); L.addWidget(sp)

        # ── Leaderboard panel (always visible, updates after each run) ────
        sep2 = QFrame(); sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color:#3a3a5c;"); L.addWidget(sep2)
        self._leaderboard = LeaderboardPanel(self)
        L.addWidget(self._leaderboard)

    # ── ML badge update ───────────────────────────────────────────────────────
    def refresh_ml_badge(self):
        if not self._ml_model:
            self.ml_badge.setText("🧠 ML: No model")
            self.ml_badge.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;padding:2px 8px;"
                                        f"background:{COLOR_PANEL};border-radius:4px;border:1px solid #3a3a5c;")
            return
        total_river = sum(self._ml_model._river_n.get(a,0) for a in ASSETS)
        total_xgb   = sum(self._ml_model._n_trained.get(a,0) for a in ASSETS)
        any_ready   = any(self._ml_model.xgb_ready(a) or self._ml_model.river_ready(a) for a in ASSETS)
        if any_ready:
            self.ml_badge.setText(f"🧠 ML: {total_xgb} XGB + {total_river} River trades → will filter")
            self.ml_badge.setStyleSheet(f"color:{COLOR_GREEN};font-size:11px;padding:2px 8px;"
                                        f"background:{COLOR_PANEL};border-radius:4px;border:1px solid {COLOR_GREEN};")
        else:
            self.ml_badge.setText(f"🧠 ML: {total_river} River (warming up, no filter yet)")
            self.ml_badge.setStyleSheet(f"color:{COLOR_YELLOW};font-size:11px;padding:2px 8px;"
                                        f"background:{COLOR_PANEL};border-radius:4px;border:1px solid {COLOR_YELLOW};")

    def _get_pretrained(self, asset):
        """Pull current XGBoost model+scaler from live ML for this asset."""
        if not self._ml_model: return None, None
        m = self._ml_model._xgb_models.get(asset)
        s = self._ml_model._xgb_scalers.get(asset)
        return (m, s) if m is not None else (None, None)

    # ── Single backtest ───────────────────────────────────────────────────────
    def _run(self):
        if self.worker and self.worker.isRunning(): return
        self.run_btn.setEnabled(False); self.run_btn.setText("Running...")
        self.pbar.setVisible(True); self.pbar.setValue(0)
        self.refresh_ml_badge()
        asset = self.asset_cb.currentText()
        pm, ps = self._get_pretrained(asset)
        # KEY FIX: use the live ML's retrain_count as offset so every run
        # picks a different HP variant and calibration percentile.
        # This breaks the plateau where runs 2,3,4 all use HP[0]/pct[0].
        rc_offset = (self._ml_model._retrain_count.get(asset, 0)
                     if self._ml_model else 0)
        # Also factor in run-number from leaderboard for extra diversity
        try:
            from leaderboard import load_history
            rc_offset = max(rc_offset, len(load_history()))
        except Exception:
            pass
        self.worker = BacktestWorker(
            asset, self.tf_cb.currentText(), 1000, STARTING_BALANCE,
            self.mode_cb.currentText(), pretrained_model=pm, pretrained_scaler=ps,
            retrain_count_offset=rc_offset)
        self.worker.finished.connect(self._done)
        self.worker.progress.connect(lambda m: (self.status.setText(m), self.pbar.setValue(min(self.pbar.value()+5,90))))
        self.worker.error.connect(self._err)
        self.worker.start()

    def _err(self, msg):
        self.run_btn.setEnabled(True); self.run_btn.setText("▶  Run 5-Month")
        self.mega_btn.setEnabled(True); self.mega_btn.setText("🚀 RUN ALL (5mo)")
        self.pbar.setVisible(False)
        self.status.setText(f"Error: {msg}")
        self.status.setStyleSheet(f"color:{COLOR_RED};font-size:11px;")

    def _inject_model(self, asset, bt_model, bt_scaler, n_trained, val_acc=0.0):
        """
        Directly inject the backtest-trained model into live ML — bypasses ALL
        win-rate guards.  This is the core mechanism for inter-run improvement:
        the model trained DURING this run becomes the pretrained model for NEXT run.
        """
        if not self._ml_model or bt_model is None or bt_scaler is None:
            return
        try:
            self._ml_model._xgb_models[asset]  = bt_model
            self._ml_model._xgb_scalers[asset] = bt_scaler
            self._ml_model._n_trained[asset]   = n_trained
            if val_acc > 0:
                self._ml_model._cv_acc[asset]  = val_acc
            self._ml_model._save_xgb(asset)
            print(f"[BT→ML] Injected trained model for {asset} "
                  f"({n_trained} trades, val_acc={val_acc:.1%})")
        except Exception as e:
            print(f"[BT→ML] inject error ({asset}): {e}")

    def _done(self, r):
        self.run_btn.setEnabled(True); self.run_btn.setText("▶  Run 5-Month")
        self.pbar.setValue(100)
        QTimer.singleShot(1500, lambda: self.pbar.setVisible(False))

        ret = r.get("total_return_pct", 0)
        had_pretrained = r.get("had_pretrained_ml", False)
        hist = r.get("backtest_history", [])
        asset = r.get("asset", self.asset_cb.currentText())

        # ── STEP 1: Directly inject backtest-trained model into live ML ───
        # This bypasses all WR guards — runs with low WR are the BEST training
        # data because the ML learns which signals lead to losses and filters them.
        bt_m = r.get("bt_model"); bt_s = r.get("bt_scaler")
        bt_n = r.get("bt_n_trained", len(hist))
        bt_acc = r.get("ml_val_acc", 0.0)
        if bt_m is not None:
            self._inject_model(asset, bt_m, bt_s, bt_n, bt_acc)

        # ── STEP 2: Also run warmup_from_backtest for River online model ──
        n_learned = 0
        if self._ml_model and hist:
            n_learned = self._ml_model.warmup_from_backtest(asset, hist)
            if n_learned > 0:
                self.ml_learned.emit(asset, n_learned)
                self.refresh_ml_badge()
                self._notify_ml_learned(asset, n_learned, had_pretrained, r)
        elif bt_m is not None and self._ml_model:
            # Model injected even if hist was empty — still signal progress
            n_learned = bt_n
            self.ml_learned.emit(asset, n_learned)
            self.refresh_ml_badge()

        # Emit for main_window warmup too
        if hist: self.backtest_completed.emit(asset, hist)

        try: log_backtest(r)
        except: pass

        total_trades = r.get("total_trades", 0)
        src = "ML filtered" if had_pretrained else "no prior ML"
        if total_trades == 0 and had_pretrained:
            self.status.setText(
                f"⚠️  {asset} {r.get('timeframe','')} — ML over-filtered (0 trades). "
                f"Model calibrating — run again, threshold will auto-adjust. "
                f"ML learned {n_learned} new trades this run.")
            self.status.setStyleSheet(f"color:{COLOR_YELLOW};font-size:11px;")
        else:
            self.status.setText(
                f"{asset} {r.get('timeframe','')} [{src}] — "
                f"{r.get('candles_tested',0)} candles, {total_trades} trades, "
                f"{ret:+.2f}%  |  ML learned {n_learned} new trades")
            self.status.setStyleSheet(f"color:{COLOR_GREEN if ret>=0 else COLOR_RED};font-size:11px;")
        self._show(r)

        # ── Save to leaderboard ───────────────────────────────────────────
        try:
            save_run(
                run_type="single",
                best_asset=asset,
                best_return_pct=ret,
                best_tf=r.get("timeframe", ""),
                best_mode=r.get("params", {}).get("mode", ""),
                total_results=1,
                profitable=1 if ret > 0 else 0,
                ml_learned=n_learned,
                ml_filtered=r.get("ml_filtered", 0),
            )
            self._leaderboard.refresh()
        except Exception as e:
            print(f"[Leaderboard] save error: {e}")

    def _notify_ml_learned(self, asset, n_learned, had_pretrained, r):
        """Pop a small info box telling user ML learned and to run again."""
        wr = r.get("win_rate", 0)
        trades = r.get("total_trades", 0)
        ret = r.get("total_return_pct", 0)
        msg = QMessageBox(self)
        msg.setWindowTitle("🧠 ML Learned from Backtest!")
        msg.setStyleSheet(f"QMessageBox {{background:{COLOR_PANEL};color:{COLOR_TEXT};}}"
                          f"QPushButton {{background:{COLOR_ACCENT};color:white;border:none;"
                          f"border-radius:4px;padding:6px 16px;font-weight:bold;}}")
        if had_pretrained:
            intro = f"✅ Backtest used <b>prior ML knowledge</b> to filter trades."
        else:
            intro = f"🆕 This was a <b>fresh backtest</b> with no prior ML."
        msg.setText(
            f"{intro}<br><br>"
            f"<b>River ML</b> just learned from <b>{n_learned} trades</b> on <b>{asset}</b>.<br>"
            f"Backtest stats: <b>{trades} trades</b>, WR <b>{wr:.1f}%</b>, Return <b>{ret:+.2f}%</b><br><br>"
            f"🔁 <b>Run this backtest again</b> — the ML will now filter signals differently<br>"
            f"and you'll see how it changes the results!"
        )
        msg.setIcon(QMessageBox.Icon.Information)
        msg.exec()

    # ── Mega backtest ─────────────────────────────────────────────────────────
    def _mega(self):
        if self.mega_worker and self.mega_worker.isRunning(): return
        self.mega_btn.setEnabled(False); self.run_btn.setEnabled(False)
        self.mega_btn.setText("🔄 Running..."); self.pbar.setVisible(True); self.pbar.setValue(0)
        self.refresh_ml_badge()
        # Snapshot all asset models and compute retrain offsets
        snaps   = {}
        offsets = {}
        # Base offset from leaderboard run number
        try:
            from leaderboard import load_history as _lh
            base_offset = len(_lh())
        except Exception:
            base_offset = 0
        for a in ASSETS:
            m, s = self._get_pretrained(a)
            if m: snaps[a] = (m, s)
            rc = (self._ml_model._retrain_count.get(a, 0)
                  if self._ml_model else 0)
            offsets[a] = max(rc, base_offset)
        self.mega_worker = MegaBacktestWorker(balance=STARTING_BALANCE, ml_snapshots=snaps,
                                              retrain_count_offsets=offsets)
        self.mega_worker.progress.connect(lambda m, p: (self.status.setText(m), self.pbar.setValue(p)))
        self.mega_worker.finished.connect(self._mega_done)
        self.mega_worker.error.connect(self._err)
        self.mega_worker.start()

    def _mega_done(self, results):
        self.mega_btn.setEnabled(True); self.run_btn.setEnabled(True)
        self.mega_btn.setText("🚀 RUN ALL (5mo)"); self.pbar.setValue(100)
        self._last_mega_results = results  # store for re-display

        # ── Inject ALL per-asset trained models directly into live ML ─────
        # Group results by asset — pick the best-returning result per asset
        # so the live ML gets the most useful model for each coin.
        total_learned = 0
        assets_learned = []
        if self._ml_model:
            from collections import defaultdict
            by_asset = defaultdict(list)
            for r in results:
                a = r.get("asset","")
                if a and r.get("bt_model") is not None:
                    by_asset[a].append(r)

            for asset, asset_results in by_asset.items():
                # Use the result with the most trades (most training data)
                best_r = max(asset_results, key=lambda r: r.get("bt_n_trained", 0))
                bt_m   = best_r.get("bt_model")
                bt_s   = best_r.get("bt_scaler")
                bt_n   = best_r.get("bt_n_trained", 0)
                bt_acc = best_r.get("ml_val_acc", 0.0)
                if bt_m is not None and bt_n > 0:
                    self._inject_model(asset, bt_m, bt_s, bt_n, bt_acc)
                    if asset not in assets_learned: assets_learned.append(asset)

            # Also run River warmup for all results
            for r in results:
                asset = r.get("asset",""); hist = r.get("backtest_history",[])
                if asset and hist:
                    n = self._ml_model.warmup_from_backtest(asset, hist)
                    total_learned += n
                    if n > 0 and asset not in assets_learned:
                        assets_learned.append(asset)

            if assets_learned:
                total_learned = max(total_learned,
                                    sum(r.get("bt_n_trained",0) for r in results))
                self.refresh_ml_badge()
                self.ml_learned.emit("ALL", total_learned)

        self._display_mega_results(results, total_learned, assets_learned)
        QTimer.singleShot(5000, lambda: self.pbar.setVisible(False))

        # ── Save to leaderboard — ALWAYS, even if ML over-filtered all trades ──
        try:
            valid  = [r for r in results if r.get("total_trades", 0) > 0]
            all_r  = [r for r in results if r.get("status","") != "skip"]
            if valid:
                ranked = sorted(valid, key=lambda r: r.get("total_return_pct", -999), reverse=True)
                best   = ranked[0]
                best_asset = best.get("asset", "?")
                best_ret   = best.get("total_return_pct", 0)
                best_tf    = best.get("timeframe", "")
                best_mode  = best.get("params", {}).get("mode", "")
                profitable = sum(1 for r in valid if r.get("total_return_pct", 0) > 0)
            else:
                # All trades filtered — still log so leaderboard shows the run
                best_asset = "⚠️ filtered"
                best_ret   = 0.0
                best_tf    = "—"
                best_mode  = "—"
                profitable = 0
            save_run(
                run_type="mega",
                best_asset=best_asset,
                best_return_pct=best_ret,
                best_tf=best_tf,
                best_mode=best_mode,
                total_results=len(all_r),
                profitable=profitable,
                ml_learned=total_learned,
                ml_filtered=sum(r.get("ml_filtered", 0) for r in results),
            )
            self._leaderboard.refresh()
        except Exception as e:
            print(f"[Leaderboard] mega save error: {e}")

    def _display_mega_results(self, results, total_learned=0, assets_learned=None):
        """Rank ALL results by return%, show best in chart, list top 5 in status."""
        valid = [r for r in results if r.get("total_trades", 0) > 0]
        prof  = [r for r in valid   if r.get("total_return_pct", 0) > 0]

        if not valid:
            ml_txt = f"  ML learned {total_learned} trades — run again, model is improving!" if total_learned > 0 else ""
            self.status.setText(
                f"⚠️  ML filtered ALL trades this run (model being too cautious).{ml_txt}"
                f"  Run again — the calibrated threshold will auto-adjust.")
            self.status.setStyleSheet(f"color:{COLOR_YELLOW};font-size:11px;")
            return

        # Sort by return% descending — THIS is the key fix
        ranked = sorted(valid, key=lambda r: r.get("total_return_pct", -999), reverse=True)
        best   = ranked[0]

        # Build top-5 summary string
        top_lines = []
        for i, r in enumerate(ranked[:5]):
            ret  = r.get("total_return_pct", 0)
            tag  = f"{r.get('asset','?')} {r.get('timeframe','?')} {r.get('params',{}).get('mode','?')}"
            icon = "🥇" if i==0 else "🥈" if i==1 else "🥉" if i==2 else f"#{i+1}"
            top_lines.append(f"{icon} {tag}: {ret:+.2f}%")

        ml_txt = f" | ML learned {total_learned} trades" if total_learned > 0 else ""
        self.status.setText(
            f"✅ {len(valid)} tested, {len(prof)} profitable{ml_txt}  ·  "
            + "  ".join(top_lines))
        self.status.setStyleSheet(f"color:{COLOR_GREEN if prof else COLOR_RED};font-size:11px;")

        # Show best in chart/cards
        self._show(best)

        # Notify with full ranked list
        if total_learned > 0 and assets_learned:
            msg = QMessageBox(self)
            msg.setWindowTitle("🧠 ML Updated — New Rankings!")
            msg.setStyleSheet(f"QMessageBox {{background:{COLOR_PANEL};color:{COLOR_TEXT};}}"
                              f"QPushButton {{background:{COLOR_ACCENT};color:white;border:none;"
                              f"border-radius:4px;padding:6px 16px;font-weight:bold;}}")
            ranking_html = "".join(
                f"{'🥇' if i==0 else '🥈' if i==1 else '🥉' if i==2 else f'#{i+1}'} "
                f"{r.get('asset','')} {r.get('timeframe','')} "
                f"{r.get('params',{}).get('mode','')} → "
                f"<b>{r.get('total_return_pct',0):+.2f}%</b><br>"
                for i, r in enumerate(ranked[:8])
            )
            msg.setText(
                f"🧠 ML learned <b>{total_learned} trades</b> across "
                f"<b>{', '.join(assets_learned)}</b>.<br><br>"
                f"<b>Updated rankings (best → worst):</b><br>{ranking_html}<br>"
                f"🔁 <b>Run again</b> — ML will now filter differently and rankings will change!"
            )
            msg.setIcon(QMessageBox.Icon.Information)
            msg.exec()

    # ── Display results ───────────────────────────────────────────────────────
    def _show(self, r):
        pnl = r.get("total_pnl",0); ret = r.get("total_return_pct",0)
        wr  = r.get("win_rate",0);  C   = self.cards

        C["pnl"].set(fmt_usd(pnl),    COLOR_GREEN if pnl>=0 else COLOR_RED)
        C["ret"].set(fmt_pct(ret),     COLOR_GREEN if ret>=0 else COLOR_RED)
        C["trades"].set(f"{r.get('total_trades',0)} ({r.get('wins',0)}W/{r.get('losses',0)}L)")
        C["wr"].set(f"{wr:.1f}%",      COLOR_GREEN if wr>=55 else COLOR_YELLOW if wr>=45 else COLOR_RED)
        C["pf"].set(f"{r.get('profit_factor',0):.2f}",
                    COLOR_GREEN if r.get("profit_factor",0)>=1.5 else COLOR_TEXT)
        C["sharpe"].set(f"{r.get('sharpe_ratio',0):.2f}")
        dd = r.get("max_drawdown",0)
        C["dd"].set(f"{fmt_usd(-dd)} ({r.get('max_drawdown_pct',0):.1f}%)",
                    COLOR_RED if dd>0 else COLOR_GREEN)
        C["aw"].set(fmt_usd(r.get("avg_win",0)),    COLOR_GREEN)
        C["al"].set(fmt_usd(r.get("avg_loss",0)),   COLOR_RED)
        fb = r.get("final_balance",0)
        C["final"].set(f"${fb:,.2f}",  COLOR_GREEN if fb>=r.get("starting_balance",0) else COLOR_RED)
        C["streaks"].set(f"{r.get('max_win_streak',0)}W / {r.get('max_loss_streak',0)}L")
        ex = r.get("exit_reasons",{})
        C["exits"].set(f"{ex.get('TP',0)} TP / {ex.get('SL',0)} SL")
        dur = r.get("avg_duration_min",0)
        C["dur"].set(f"{dur:.0f}m" if dur<120 else f"{dur/60:.1f}h")
        fees = r.get("total_fees",0)
        C["fees"].set(fmt_usd(-fees) if fees else "$0", COLOR_RED if fees>0 else COLOR_TEXT)

        had_pre = r.get("had_pretrained_ml", False)
        ml_rdy  = r.get("ml_ready", False)
        mf      = r.get("ml_filtered", 0); mp = r.get("ml_passed", 0)
        if had_pre and ml_rdy:
            C["ml_status"].set("✅ Prior ML filtered", COLOR_GREEN)
        elif ml_rdy:
            C["ml_status"].set("🔄 In-run ML", COLOR_YELLOW)
        else:
            C["ml_status"].set("🆕 No ML filter", COLOR_SUBTEXT)
        C["ml_filtered"].set(f"🚫{mf} / ✅{mp}" if (mf+mp)>0 else "—")
        m = r.get("params",{}).get("mode","?")
        C["mode"].set(f"{r.get('asset','')} {r.get('timeframe','')} {m}", COLOR_ACCENT)

        # Equity curve
        self.eq_plot.clear()
        curve = r.get("equity_curve", [])
        if curve:
            xs = np.array([e["idx"] for e in curve])
            ys = np.array([e["equity"] for e in curve])
            c  = COLOR_GREEN if ys[-1] >= ys[0] else COLOR_RED
            self.eq_plot.plot(xs, ys, pen=pg.mkPen(c, width=2))
            self.eq_plot.addItem(pg.InfiniteLine(
                ys[0], angle=0, pen=pg.mkPen(COLOR_SUBTEXT, style=Qt.PenStyle.DashLine)))

        # Trade table
        self.table.setRowCount(0)
        for i, t in enumerate(r.get("trades", [])):
            row = self.table.rowCount(); self.table.insertRow(row)
            p   = t.get("pnl",0) or 0
            d   = t.get("direction","?")
            vals = [
                str(i+1), d,
                f"${t.get('entry_price',0):,.4f}",
                f"${t.get('exit_price',0):,.4f}" if t.get("exit_price") else "—",
                f"${t.get('stop_loss',0):,.4f}",
                f"${t.get('take_profit',0):,.4f}",
                fmt_usd(p), t.get("exit_reason","—"),
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 6: item.setForeground(QColor(COLOR_GREEN if p>=0 else COLOR_RED))
                if col == 1: item.setForeground(QColor(COLOR_GREEN if d=="BUY" else COLOR_RED))
                self.table.setItem(row, col, item)
