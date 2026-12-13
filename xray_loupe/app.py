"""Сборка приложения: QApplication, тёмная тема, окно, глобальные горячие клавиши."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from . import winutil
from .config import Settings
from .consultant import Consultant
from .engines.fast import FastDefectEngine
from .hotkeys import start_global_hotkeys, stop_global_hotkeys
from .mainwindow import MainWindow


def _dark_palette() -> QPalette:
    p = QPalette()
    window = QColor(30, 32, 36)
    text = QColor(220, 223, 228)
    base = QColor(22, 24, 27)
    button = QColor(42, 45, 50)
    highlight = QColor(38, 132, 255)
    p.setColor(QPalette.ColorRole.Window, window)
    p.setColor(QPalette.ColorRole.WindowText, text)
    p.setColor(QPalette.ColorRole.Base, base)
    p.setColor(QPalette.ColorRole.AlternateBase, window)
    p.setColor(QPalette.ColorRole.Text, text)
    p.setColor(QPalette.ColorRole.Button, button)
    p.setColor(QPalette.ColorRole.ButtonText, text)
    p.setColor(QPalette.ColorRole.Highlight, highlight)
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.ColorRole.ToolTipBase, button)
    p.setColor(QPalette.ColorRole.ToolTipText, text)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(120, 124, 130))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(120, 124, 130))
    return p


def main() -> int:
    winutil.make_dpi_aware()  # до создания QApplication
    app = QApplication(sys.argv)
    app.setApplicationName("XRayLoupe")
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())

    settings = Settings.load()

    try:
        engine = FastDefectEngine(settings.device)
    except Exception as e:
        QMessageBox.critical(None, "XRayLoupe", f"Не удалось инициализировать движок:\n{e}")
        return 1

    consultant = Consultant(settings.consultant_model, settings.consultant_4bit)
    win = MainWindow(settings, engine, consultant)
    win.show()

    bridge = start_global_hotkeys()
    if bridge is not None:
        bridge.new_region.connect(win.new_region, Qt.ConnectionType.QueuedConnection)
    else:
        win.set_hotkeys_unavailable()

    rc = app.exec()
    stop_global_hotkeys(bridge)
    return rc
