# chart_widget.py — Candlestick chart + RSI + equity curve.

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPicture, QPainter
from config import (COLOR_BG, COLOR_PANEL, COLOR_TEXT, COLOR_SUBTEXT,
    COLOR_BULL, COLOR_BEAR, COLOR_ACCENT, COLOR_GREEN, COLOR_RED, COLOR_YELLOW,
    ASSETS, TIMEFRAMES, CHART_CANDLES_DISPLAY)

_COMBO_CSS = lambda: f"""QComboBox {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};border:1px solid #3a3a5c;border-radius:4px;padding:2px 8px;font-size:12px;}}
QComboBox::drop-down {{border:none;}} QComboBox QAbstractItemView {{background-color:{COLOR_PANEL};color:{COLOR_TEXT};selection-background-color:{COLOR_ACCENT};}}"""


class CandlestickItem(pg.GraphicsObject):
    def __init__(self, data):
        super().__init__(); self.data = data; self._gen()

    def _gen(self):
        from PyQt6.QtCore import QRectF, QPointF
        self.picture = QPicture(); p = QPainter(self.picture)
        for (i, o, h, l, c) in self.data:
            col = COLOR_BULL if c >= o else COLOR_BEAR
            p.setPen(pg.mkPen(col)); p.setBrush(pg.mkBrush(col))
            p.drawLine(QPointF(i,l), QPointF(i,h))
            p.drawRect(QRectF(i-0.35, min(o,c), 0.7, abs(c-o) or 0.0001))
        p.end()

    def paint(self, p, *a): p.drawPicture(0, 0, self.picture)
    def boundingRect(self): return pg.QtCore.QRectF(self.picture.boundingRect())


class ChartWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_asset = "BTCUSDT"; self.current_tf = "1h"
        self._build()

    def _build(self):
        L = QVBoxLayout(self); L.setContentsMargins(4,4,4,4); L.setSpacing(4)
        tb = QHBoxLayout(); tb.setSpacing(8)
        self.asset_combo = QComboBox(); self.asset_combo.addItems(ASSETS); self.asset_combo.setStyleSheet(_COMBO_CSS())
        self.asset_combo.currentTextChanged.connect(lambda a: setattr(self,'current_asset',a))
        self.tf_combo = QComboBox(); self.tf_combo.addItems(TIMEFRAMES); self.tf_combo.setCurrentText("1h"); self.tf_combo.setStyleSheet(_COMBO_CSS())
        self.tf_combo.currentTextChanged.connect(lambda t: setattr(self,'current_tf',t))
        self.price_label = QLabel("— —"); self.price_label.setStyleSheet(f"color:{COLOR_TEXT};font-size:16px;font-weight:bold;")
        for w in [QLabel("Asset:"),self.asset_combo,QLabel("TF:"),self.tf_combo]: tb.addWidget(w)
        tb.addStretch(); tb.addWidget(self.price_label); L.addLayout(tb)

        def _plot(h=None, label=None):
            p = pg.PlotWidget(background=COLOR_PANEL); p.showGrid(x=True,y=True,alpha=0.15)
            p.getAxis("left").setTextPen(COLOR_SUBTEXT); p.getAxis("bottom").setTextPen(COLOR_SUBTEXT)
            if h: p.setMaximumHeight(h)
            if label: p.setLabel("left",label,color=COLOR_SUBTEXT,size="9pt"); p.getAxis("bottom").hide()
            return p

        self.candle_plot = _plot(); self.candle_plot.setMinimumHeight(280)
        self.candle_plot.setLabel("left","Price",color=COLOR_SUBTEXT); L.addWidget(self.candle_plot, stretch=4)
        self.rsi_plot = _plot(90,"RSI"); self.rsi_plot.setYRange(0,100)
        self.rsi_plot.addItem(pg.InfiniteLine(70,angle=0,pen=pg.mkPen(COLOR_RED,style=Qt.PenStyle.DashLine)))
        self.rsi_plot.addItem(pg.InfiniteLine(30,angle=0,pen=pg.mkPen(COLOR_GREEN,style=Qt.PenStyle.DashLine)))
        L.addWidget(self.rsi_plot, stretch=1)
        self.equity_plot = _plot(90,"Equity"); L.addWidget(self.equity_plot, stretch=1)
        self.rsi_plot.setXLink(self.candle_plot)
        self.setStyleSheet(f"background-color:{COLOR_BG};")

    def update_chart(self, tf_data, signals, current_price):
        df = tf_data.get(self.current_tf)
        if df is None or df.empty: return
        df = df.tail(CHART_CANDLES_DISPLAY).reset_index(drop=True); n = len(df); xs = np.arange(n)
        self.price_label.setText(f"${current_price:,.2f}")
        self.candle_plot.clear()
        self.candle_plot.addItem(CandlestickItem(list(zip(xs,df["open"].values,df["high"].values,df["low"].values,df["close"].values))))
        self.candle_plot.addItem(pg.FillBetweenItem(pg.PlotDataItem(xs,df["bb_upper"].values),pg.PlotDataItem(xs,df["bb_lower"].values),brush=pg.mkBrush(QColor(124,58,237,25))))
        self.candle_plot.plot(xs,df["bb_upper"].values,pen=pg.mkPen(COLOR_ACCENT,width=1,style=Qt.PenStyle.DashLine))
        self.candle_plot.plot(xs,df["bb_lower"].values,pen=pg.mkPen(COLOR_ACCENT,width=1,style=Qt.PenStyle.DashLine))
        self.candle_plot.plot(xs,df["ema_fast"].values,pen=pg.mkPen(COLOR_YELLOW,width=1.5))
        self.candle_plot.plot(xs,df["ema_slow"].values,pen=pg.mkPen(COLOR_GREEN,width=1.5))
        for idx, d in signals:
            if 0 <= idx < n:
                p = float(df.iloc[idx]["close"])
                sym,c,off = ("t1",COLOR_GREEN,0.998) if d==1 else ("t",COLOR_RED,1.002)
                self.candle_plot.addItem(pg.ScatterPlotItem(x=[idx],y=[p*off],symbol=sym,size=14,pen=pg.mkPen(c),brush=pg.mkBrush(c)))
        self.rsi_plot.clear()
        self.rsi_plot.addItem(pg.InfiniteLine(70,angle=0,pen=pg.mkPen(COLOR_RED,style=Qt.PenStyle.DashLine)))
        self.rsi_plot.addItem(pg.InfiniteLine(30,angle=0,pen=pg.mkPen(COLOR_GREEN,style=Qt.PenStyle.DashLine)))
        self.rsi_plot.plot(xs,df["rsi"].values,pen=pg.mkPen(COLOR_ACCENT,width=1.5))

    def update_equity_curve(self, equity_df):
        self.equity_plot.clear()
        if equity_df.empty: return
        ys = equity_df["balance"].values; xs = np.arange(len(ys))
        c = COLOR_GREEN if ys[-1] >= ys[0] else COLOR_RED
        self.equity_plot.plot(xs,ys,pen=pg.mkPen(c,width=2))
        self.equity_plot.addItem(pg.FillBetweenItem(pg.PlotDataItem(xs,ys),pg.PlotDataItem(xs,np.full_like(ys,ys[0])),brush=pg.mkBrush(QColor(c).darker(180))))
