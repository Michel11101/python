# stats_widget.py — Per-asset stats, ML cards, trade log.

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QFileDialog)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from database import export_trades_csv
from config import (COLOR_BG, COLOR_PANEL, COLOR_TEXT, COLOR_SUBTEXT,
    COLOR_GREEN, COLOR_RED, COLOR_ACCENT, COLOR_YELLOW, fmt_usd, fmt_pct, ASSETS)


class _Card(QWidget):
    def __init__(self, key, value="—", color=None):
        super().__init__()
        L = QVBoxLayout(self); L.setContentsMargins(8,6,8,6); L.setSpacing(2)
        self.k = QLabel(key); self.k.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;")
        self.v = QLabel(value); self.v.setStyleSheet(f"color:{color or COLOR_TEXT};font-size:13px;font-weight:bold;")
        L.addWidget(self.k); L.addWidget(self.v)
        self.setStyleSheet(f"background-color:{COLOR_PANEL};border-radius:6px;border:1px solid #3a3a5c;")
    def set(self, value, color=None):
        self.v.setText(value); self.v.setStyleSheet(f"color:{color or COLOR_TEXT};font-size:13px;font-weight:bold;")


class StatsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent); self._build()

    def _build(self):
        L = QVBoxLayout(self); L.setContentsMargins(4,4,4,4); L.setSpacing(6)
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(f"QTabWidget::pane {{border:1px solid #3a3a5c;background:{COLOR_BG};}} "
            f"QTabBar::tab {{background:{COLOR_PANEL};color:{COLOR_SUBTEXT};padding:6px 14px;border-radius:4px 4px 0 0;}} "
            f"QTabBar::tab:selected {{background:{COLOR_ACCENT};color:white;}}")
        self.tabs.addTab(self._overview_tab(), "Overview")
        self.tabs.addTab(self._asset_tab(), "Per Asset")
        self.tabs.addTab(self._ml_tab(), "ML Models")
        self.tabs.addTab(self._log_tab(), "Trade Log")
        L.addWidget(self.tabs)
        btn = QPushButton("⬇  Export CSV"); btn.clicked.connect(self._export)
        btn.setStyleSheet(f"QPushButton {{background-color:{COLOR_ACCENT};color:white;border:none;border-radius:6px;padding:8px;font-size:13px;font-weight:bold;}} QPushButton:hover {{background-color:#6d28d9;}}")
        L.addWidget(btn); self.setStyleSheet(f"background-color:{COLOR_BG};")

    def _overview_tab(self):
        w = QWidget(); L = QVBoxLayout(w); L.setContentsMargins(8,8,8,8); L.setSpacing(8)
        g = QHBoxLayout(); c1, c2 = QVBoxLayout(), QVBoxLayout()
        self.c_pnl=_Card("Total P&L"); self.c_return=_Card("Return %")
        self.c_wr=_Card("Win Rate"); self.c_trades=_Card("Total Trades")
        self.c_sharpe=_Card("Sharpe"); self.c_dd=_Card("Max Drawdown")
        self.c_aw=_Card("Avg Win"); self.c_al=_Card("Avg Loss")
        self.c_dur=_Card("Avg Duration"); self.c_pf=_Card("Profit Factor")
        for c in [self.c_pnl,self.c_wr,self.c_sharpe,self.c_aw,self.c_dur]: c1.addWidget(c)
        for c in [self.c_return,self.c_trades,self.c_dd,self.c_al,self.c_pf]: c2.addWidget(c)
        g.addLayout(c1); g.addLayout(c2); L.addLayout(g)
        self.best_lbl=QLabel("—"); self.best_lbl.setStyleSheet(f"color:{COLOR_GREEN};font-size:12px;"); self.best_lbl.setWordWrap(True)
        self.worst_lbl=QLabel("—"); self.worst_lbl.setStyleSheet(f"color:{COLOR_RED};font-size:12px;"); self.worst_lbl.setWordWrap(True)
        for lbl,val in [("Best Trade",self.best_lbl),("Worst Trade",self.worst_lbl)]:
            h=QLabel(lbl); h.setStyleSheet(f"color:{COLOR_SUBTEXT};font-size:11px;"); L.addWidget(h); L.addWidget(val)
        L.addStretch(); w.setStyleSheet(f"background-color:{COLOR_BG};"); return w

    def _asset_tab(self):
        w = QWidget(); L = QVBoxLayout(w); L.setContentsMargins(8,8,8,8); L.setSpacing(10)
        self.asset_cards = {}
        for a in ASSETS:
            lbl=QLabel(a); lbl.setStyleSheet(f"color:{COLOR_ACCENT};font-size:13px;font-weight:bold;"); L.addWidget(lbl)
            r=QHBoxLayout(); cards={"wr":_Card("Win Rate"),"pnl":_Card("P&L"),"n":_Card("Trades")}
            for c in cards.values(): r.addWidget(c)
            L.addLayout(r); self.asset_cards[a]=cards
        L.addStretch(); w.setStyleSheet(f"background-color:{COLOR_BG};"); return w

    def _ml_tab(self):
        w = QWidget(); L = QVBoxLayout(w); L.setContentsMargins(8,8,8,8); L.setSpacing(10)
        self.ml_cards = {}
        for a in ASSETS:
            lbl=QLabel(a); lbl.setStyleSheet(f"color:{COLOR_ACCENT};font-size:13px;font-weight:bold;"); L.addWidget(lbl)
            r=QHBoxLayout()
            cards={"acc":_Card("CV Accuracy"),"thresh":_Card("Threshold"),
                   "recent_wr":_Card("Recent WR"),"status":_Card("Status"),"n":_Card("Trades")}
            for c in cards.values(): r.addWidget(c)
            L.addLayout(r); self.ml_cards[a]=cards
        L.addStretch(); w.setStyleSheet(f"background-color:{COLOR_BG};"); return w

    def _log_tab(self):
        w = QWidget(); L = QVBoxLayout(w); L.setContentsMargins(4,4,4,4)
        self.trade_table=QTableWidget(); self.trade_table.setColumnCount(7)
        self.trade_table.setHorizontalHeaderLabels(["Asset","Dir","Entry","Exit","P&L","Reason","Conf"])
        self.trade_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.trade_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trade_table.setStyleSheet(f"QTableWidget {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};gridline-color:#3a3a5c;font-size:11px;border:none;}} "
            f"QHeaderView::section {{background-color:{COLOR_BG};color:{COLOR_SUBTEXT};padding:4px;border:1px solid #3a3a5c;font-size:11px;}}")
        L.addWidget(self.trade_table); w.setStyleSheet(f"background-color:{COLOR_BG};"); return w

    def update_stats(self, all_stats):
        s=all_stats.get("ALL",{}); pnl=s.get("total_pnl",0); ret=s.get("total_return_pct",0); wr=s.get("win_rate",0)
        self.c_pnl.set(fmt_usd(pnl), COLOR_GREEN if pnl>=0 else COLOR_RED)
        self.c_return.set(fmt_pct(ret), COLOR_GREEN if ret>=0 else COLOR_RED)
        self.c_wr.set(f"{wr:.1f}%", COLOR_GREEN if wr>=55 else COLOR_YELLOW if wr>=45 else COLOR_RED)
        self.c_trades.set(str(s.get("total_trades",0))); self.c_sharpe.set(f"{s.get('sharpe_ratio',0):.2f}")
        dd=s.get("max_drawdown",0); self.c_dd.set(fmt_usd(-dd), COLOR_RED if dd>0 else COLOR_GREEN)
        self.c_aw.set(fmt_usd(s.get("avg_win",0)),COLOR_GREEN); self.c_al.set(fmt_usd(s.get("avg_loss",0)),COLOR_RED)
        dur=s.get("avg_duration_min",0); self.c_dur.set(f"{dur:.0f} min" if dur<120 else f"{dur/60:.1f} hr")
        self.c_pf.set(f"{s.get('profit_factor',0):.2f}")
        for key,lbl in [("best_trade",self.best_lbl),("worst_trade",self.worst_lbl)]:
            t=s.get(key)
            if t: lbl.setText(f"{t['asset']} {t['direction']} {fmt_usd(t['pnl'] or 0)}")
        for a in ASSETS:
            ast=all_stats.get(a,{}); cards=self.asset_cards.get(a,{})
            if not cards: continue
            aw=ast.get("win_rate",0); cards["wr"].set(f"{aw:.1f}%", COLOR_GREEN if aw>=55 else COLOR_YELLOW if aw>=45 else COLOR_RED)
            ap=ast.get("total_pnl",0); cards["pnl"].set(fmt_usd(ap), COLOR_GREEN if ap>=0 else COLOR_RED)
            cards["n"].set(str(ast.get("total_trades",0)))

    def update_ml_stats(self, ml_model, trade_counts):
        for a in ASSETS:
            cards=self.ml_cards.get(a,{})
            if not cards: continue
            cnt=trade_counts.get(a,0); xr=ml_model.xgb_ready(a); rr=ml_model.river_ready(a)
            acc=ml_model.get_accuracy(a); thresh=ml_model.get_threshold(a)
            rwr=ml_model.get_recent_wr(a); rn=ml_model._river_n.get(a,0)
            if xr and rr:   status_txt,status_col=f"XGB+River({rn})",COLOR_GREEN
            elif rr:        status_txt,status_col=f"River({rn}) only",COLOR_YELLOW
            elif xr:        status_txt,status_col="XGB only",COLOR_YELLOW
            else:           status_txt,status_col=f"Boot {cnt}t R={rn}",COLOR_SUBTEXT
            cards["acc"].set(f"{acc:.1%}" if xr else (f"R:{rn}" if rr else "—"),
                COLOR_GREEN if acc>=0.55 else COLOR_YELLOW if xr else COLOR_SUBTEXT)
            cards["thresh"].set(f"{thresh:.2f}", COLOR_GREEN if thresh<0.55 else COLOR_YELLOW if thresh<0.65 else COLOR_RED)
            cards["recent_wr"].set(f"{rwr:.0%}" if cnt>3 else "—",
                COLOR_GREEN if rwr>=0.55 else COLOR_YELLOW if rwr>=0.45 else COLOR_RED if cnt>3 else COLOR_SUBTEXT)
            cards["status"].set(status_txt,status_col); cards["n"].set(f"{cnt}")

    def update_trade_log(self, trades):
        self.trade_table.setRowCount(0)
        for t in trades:
            row=self.trade_table.rowCount(); self.trade_table.insertRow(row)
            pnl=t.get("pnl") or 0; conf=t.get("ml_confidence") or 0
            vals=[t.get("asset",""),t.get("direction",""),f"${t.get('entry_price',0):,.2f}",
                  f"${t.get('exit_price',0):,.2f}" if t.get("exit_price") else "Open",
                  fmt_usd(pnl),t.get("exit_reason","Open"),f"{conf:.0%}"]
            for col,text in enumerate(vals):
                item=QTableWidgetItem(text); item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col==4: item.setForeground(QColor(COLOR_GREEN if pnl>=0 else COLOR_RED))
                self.trade_table.setItem(row,col,item)

    def _export(self):
        path,_=QFileDialog.getSaveFileName(self,"Export","trades.csv","CSV (*.csv)")
        if path: export_trades_csv(path)
