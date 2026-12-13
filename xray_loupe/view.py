"""Отрисовка лупы: увеличенный кадр + рамки находок + тепловая карта аномальностей.

1× = кадр вписан в окно; зум 1..8 умножается поверх. Колесо — зум «под курсором»,
перетаскивание мышью — панорамирование при увеличении.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .consultant import ConsultantDefect
from .engines.fast import Detection

# цвета рамок: движок → по типу дефекта, консультант → голубой
DETECTION_COLORS = {
    "pore": QColor(255, 59, 48),        # красный
    "inclusion": QColor(255, 149, 0),   # оранжевый
    "crack": QColor(255, 45, 136),      # розово-малиновый
    "tungsten": QColor(255, 230, 48),   # жёлтый
    "consultant": QColor(40, 200, 255), # голубой
}


def zmap_to_rgba(zmap: np.ndarray) -> np.ndarray:
    """Карта аномальности → RGBA-оверлей (цветовая схема inferno, полупрозрачный)."""
    z8 = (np.clip(zmap, 0.0, 1.0) * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(z8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    alpha = (np.clip(zmap, 0.0, 1.0) * 150).astype(np.uint8)
    return np.ascontiguousarray(np.dstack([rgb, alpha]))


class LoupeView(QWidget):
    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self._frame: Optional[np.ndarray] = None
        self._qimg: Optional[QImage] = None
        self._zmap: Optional[np.ndarray] = None
        self._zimg: Optional[QImage] = None
        self._dets: List[Detection] = []
        self._consult_dets: List[ConsultantDefect] = []
        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._show_heatmap = False
        self._paused = False
        self._drag_start: Optional[QPointF] = None
        self._pan_at_drag = QPointF(0.0, 0.0)

    # ------------------------------------------------------------ данные

    def set_frame(self, frame: np.ndarray, dets: List[Detection], zmap: Optional[np.ndarray] = None) -> None:
        self._frame = frame
        self._dets = dets
        self._zmap = zmap
        h, w = frame.shape[:2]
        self._qimg = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self._zimg = zmap_to_rgba(zmap) if (zmap is not None and self._show_heatmap) else None
        self.update()

    def set_consultant(self, defects: Optional[List[ConsultantDefect]]) -> None:
        self._consult_dets = defects or []
        self.update()

    def set_heatmap(self, on: bool) -> None:
        self._show_heatmap = on
        self._zimg = zmap_to_rgba(self._zmap) if (on and self._zmap is not None) else None
        self.update()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(1.0, min(8.0, zoom))
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom(self) -> float:
        return self._zoom

    # ------------------------------------------------------------ геометрия

    def _layout(self) -> tuple:
        """→ (масштаб k, ox, oy, ширина, высота кадра в экранных координатах)."""
        if self._frame is None:
            return 1.0, 0.0, 0.0, 0.0, 0.0
        fh, fw = self._frame.shape[:2]
        cw, ch = self.width(), self.height()
        k0 = min(cw / fw, ch / fh)
        k = k0 * self._zoom
        sw, sh = fw * k, fh * k
        bx, by = (cw - sw) / 2.0, (ch - sh) / 2.0
        ox = bx if sw <= cw else min(0.0, max(cw - sw, bx + self._pan.x()))
        oy = by if sh <= ch else min(0.0, max(ch - sh, by + self._pan.y()))
        return k, ox, oy, sw, sh

    # ------------------------------------------------------------ мышь

    def wheelEvent(self, ev) -> None:
        steps = ev.angleDelta().y() / 120.0
        if steps == 0 or self._frame is None:
            return
        k, ox, oy, _, _ = self._layout()
        pos = ev.position()
        # координата кадра под курсором до зума
        fx = (pos.x() - ox) / k
        fy = (pos.y() - oy) / k
        self._zoom = max(1.0, min(8.0, self._zoom * (1.15 ** steps)))
        fh, fw = self._frame.shape[:2]
        k2 = min(self.width() / fw, self.height() / fh) * self._zoom
        bx, by = (self.width() - fw * k2) / 2.0, (self.height() - fh * k2) / 2.0
        # держим точку под курсором на месте
        self._pan = QPointF((pos.x() - fx * k2) - bx, (pos.y() - fy * k2) - by)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_start = ev.position()
            self._pan_at_drag = QPointF(self._pan)

    def mouseMoveEvent(self, ev) -> None:
        if self._drag_start is not None:
            d = ev.position() - self._drag_start
            self._pan = QPointF(self._pan_at_drag.x() + d.x(), self._pan_at_drag.y() + d.y())
            self.update()

    def mouseReleaseEvent(self, ev) -> None:
        self._drag_start = None

    # ------------------------------------------------------------ отрисовка

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 19, 22))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if self._frame is None or self._qimg is None:
            p.setPen(QColor(150, 155, 165))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Область не выбрана.\nНажмите «Новая область» или Ctrl+Alt+R\nи протяните рамку по снимку.")
            p.end()
            return

        k, ox, oy, sw, sh = self._layout()
        target = QRectF(ox, oy, sw, sh)
        p.drawImage(target, self._qimg)
        if self._show_heatmap and self._zimg is not None:
            p.setOpacity(0.85)
            p.drawImage(target, self._zimg)
            p.setOpacity(1.0)

        # рамки находок быстрого движка
        f = QFont()
        f.setPointSize(max(8, int(9 * self._zoom ** 0.25)))
        p.setFont(f)
        for i, d in enumerate(self._dets, 1):
            color = DETECTION_COLORS.get(d.kind, QColor(255, 255, 255))
            rect = QRectF(ox + d.x * k, oy + d.y * k, d.w * k, d.h * k)
            pen = QPen(color, 2)
            p.setPen(pen)
            p.drawRect(rect)
            label = f"{i}. {d.label} {round(d.score * 100)}%"
            p.fillRect(p.fontMetrics().boundingRect(label).translated(int(rect.x()), int(rect.y()) - 16),
                       QColor(0, 0, 0, 160))
            p.drawText(int(rect.x()), int(rect.y()) - 4, label)

        # рамки консультанта (голубые)
        for d in self._consult_dets:
            rect = QRectF(ox + d.x * k, oy + d.y * k, d.w * k, d.h * k)
            p.setPen(QPen(DETECTION_COLORS["consultant"], 2, Qt.PenStyle.DashLine))
            p.drawRect(rect)
            label = f"{d.label} {round(d.confidence * 100)}%"
            p.setPen(DETECTION_COLORS["consultant"])
            p.fillRect(p.fontMetrics().boundingRect(label).translated(int(rect.x()), int(rect.bottom()) + 2),
                       QColor(0, 0, 0, 160))
            p.drawText(int(rect.x()), int(rect.bottom()) + 14, label)

        if self._paused:
            p.fillRect(0, 0, self.width(), 26, QColor(200, 40, 40, 200))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRectF(8, 2, 300, 22), Qt.AlignmentFlag.AlignLeft, "СТОП-КАДР (Space — продолжить)")
        p.end()
