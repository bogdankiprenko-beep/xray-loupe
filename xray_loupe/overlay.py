"""Оверлеи: выбор области «протягиванием» и постоянная рамка области захвата.

Координаты: регион хранится в физических пикселях виртуального экрана (как его
видят mss и winutil). Преобразование в логические пиксели Qt — через
devicePixelRatio экрана. Это точно при одинаковом масштабе всех мониторов
(одиночный экран ноутбука — идеальный случай); ограничение описано в README.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import winutil
from .capture import Region


def dpr_for_logical_point(p: QPoint) -> float:
    scr = QGuiApplication.screenAt(p) or QGuiApplication.primaryScreen()
    return float(scr.devicePixelRatio() or 1.0)


def physical_to_logical(region: Region, dpr: float) -> QRect:
    return QRect(
        round(region.left / dpr), round(region.top / dpr),
        max(1, round(region.width / dpr)), max(1, round(region.height / dpr)),
    )


def logical_to_physical(rect: QRect, dpr: float) -> Region:
    return Region(
        round(rect.x() * dpr), round(rect.y() * dpr),
        max(8, round(rect.width() * dpr)), max(8, round(rect.height() * dpr)),
    )


class RegionPicker(QWidget):
    """Полупрозрачный оверлей на весь экран под курсором: протяните рамку."""

    picked = Signal(object)    # Region (физ. пиксели)
    cancelled = Signal()

    def __init__(self):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        scr = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self._geo: QRect = scr.geometry()          # логические координаты этого экрана
        self._dpr: float = float(scr.devicePixelRatio() or 1.0)
        self.setGeometry(self._geo)

        self._origin: Optional[QPoint] = None
        self._cur: Optional[QPoint] = None

    # ------------------------------------------------------------ события
    # _origin/_cur хранятся в координатах виджета (paintEvent работает локально);
    # в глобальные логические координаты переводим только при release.

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._origin = ev.position().toPoint()
            self._cur = self._origin
            self.update()

    def mouseMoveEvent(self, ev) -> None:
        if self._origin is not None:
            self._cur = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        local = QRect(self._origin, ev.position().toPoint()).normalized()
        self.close()
        if local.width() * local.height() < 256:  # случайный клик — отмена
            self.cancelled.emit()
        else:
            self.picked.emit(
                logical_to_physical(local.translated(self._geo.topLeft()), self._dpr))

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.close()
            self.cancelled.emit()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))
        if self._origin is not None and self._cur is not None:
            rect = QRect(self._origin, self._cur).normalized()
            # затемняем всё вне выделения ещё сильнее
            p.fillRect(0, 0, rect.x(), self.height(), QColor(0, 0, 0, 60))
            p.fillRect(rect.x() + rect.width(), 0,
                       self.width() - rect.x() - rect.width(), self.height(), QColor(0, 0, 0, 60))
            p.fillRect(rect.x(), 0, rect.width(), rect.y(), QColor(0, 0, 0, 60))
            p.fillRect(rect.x(), rect.y() + rect.height(), rect.width(),
                       self.height() - rect.y() - rect.height(), QColor(0, 0, 0, 60))
            p.setPen(QPen(QColor(255, 214, 10), 2))
            p.drawRect(rect)
            p.setPen(QPen(QColor(255, 214, 10)))
            f = QFont()
            f.setPointSize(10)
            p.setFont(f)
            p.drawText(rect.adjusted(0, -22, 0, -6), Qt.AlignmentFlag.AlignCenter,
                       f"{rect.width()} × {rect.height()} px")
        p.end()

    def show_picker(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()


class RegionFrame(QWidget):
    """Тонкая рамка поверх области захвата: прозрачна для мыши и для захвата экрана."""

    region_changed = Signal(object)  # Region (физ. пиксели) — после перетаскивания

    def __init__(self):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._native_configured = False
        self._region: Optional[Region] = None
        self._dpr = 1.0
        self._grip = _GripHandle(self)
        self._grip.moved.connect(self._on_grip_moved)

    def set_region(self, region: Region) -> None:
        center = physical_to_logical(region, 1.0).center()
        dpr = dpr_for_logical_point(center)
        self._region = region
        self._dpr = dpr
        rect = physical_to_logical(region, dpr)
        self.setGeometry(rect)
        if not self.isVisible():
            self.show()
        if not self._native_configured:
            hwnd = int(self.winId())
            winutil.make_click_through(hwnd)
            winutil.exclude_from_capture(hwnd)
            self._native_configured = True
        self._grip.place(rect, dpr)
        self.update()

    def _on_grip_moved(self, dx_logical: int, dy_logical: int) -> None:
        """Ручку потянули: сдвигаем область на дельту (логические px → физические)."""
        if self._region is None:
            return
        dx = round(dx_logical * self._dpr)
        dy = round(dy_logical * self._dpr)
        r = self._region
        self.region_changed.emit(
            Region(r.left + dx, r.top + dy, r.width, r.height))

    def hide_frame(self) -> None:
        self._grip.hide()
        self.hide()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(1, 1, -2, -2)
        p.setPen(QPen(QColor(0, 230, 118), 2))
        p.drawRect(r)
        # угловые засечки
        p.setPen(QPen(QColor(0, 230, 118), 4))
        L = 14
        corners = (
            (r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
            (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1),
        )
        for cx, cy, dx, dy in corners:
            p.drawLine(cx, cy, cx + dx * L, cy)
            p.drawLine(cx, cy, cx, cy + dy * L)
        p.end()


class _GripHandle(QWidget):
    """Маленькая ручка в углу рамки: за неё область можно перетаскивать мышью.

    Отдельное окно, потому что сама рамка сквозная для мыши (клики проходят
    в приложение под ней). Ручка тоже исключена из захвата экрана.
    """

    moved = Signal(int, int)   # дельта в логических px (приращение за событие)

    SIZE = 22

    def __init__(self, parent_frame: "RegionFrame"):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("Перетащите, чтобы переместить область захвата")
        self._press: Optional[QPoint] = None
        self._native = False
        self._dpr = 1.0

    def place(self, frame_rect: QRect, dpr: float) -> None:
        self._dpr = dpr
        self.move(frame_rect.x() - self.SIZE // 2, frame_rect.y() - self.SIZE // 2)
        if not self.isVisible():
            self.show()
            self.raise_()
        if not self._native:
            hwnd = int(self.winId())
            winutil.exclude_from_capture(hwnd)
            self._native = True
        self.update()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press = QCursor.pos()
            ev.accept()

    def mouseMoveEvent(self, ev) -> None:
        if self._press is None:
            return
        cur = QCursor.pos()
        d = cur - self._press
        if d.x() or d.y():
            self._press = cur
            self.moved.emit(d.x(), d.y())
        ev.accept()

    def mouseReleaseEvent(self, ev) -> None:
        self._press = None
        ev.accept()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(0, 230, 118, 235))
        p.setPen(QPen(QColor(20, 20, 20, 200), 1.5))
        p.drawEllipse(self.rect().adjusted(1, 1, -2, -2))
        p.setPen(QPen(QColor(255, 255, 255, 230), 1.6))
        cx, cy = self.width() // 2, self.height() // 2
        for dx, dy in ((1, 0), (0, 1)):
            p.drawLine(cx - 4 * dx, cy - 4 * dy, cx + 4 * dx, cy + 4 * dy)
        p.end()
