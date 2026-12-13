"""Дымовой тест GUI без показа окна: собираем MainWindow, даём поработать 3 с.

QT_QPA_PLATFORM=offscreen — окно не появляется на экране, но весь конвейер
(QApplication → MainWindow → рабочий поток → захват → движок → view) работает.
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QTimer

from xray_loupe import winutil
from xray_loupe.config import Settings
from xray_loupe.app import _dark_palette
from xray_loupe.consultant import Consultant
from xray_loupe.engines.fast import FastDefectEngine
from xray_loupe.mainwindow import MainWindow

from PySide6.QtWidgets import QApplication


def main() -> int:
    winutil.make_dpi_aware()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())

    settings = Settings.load()
    vl, vt, vw, vh = winutil.virtual_screen_bounds()
    settings.region = winutil.clamp_region(
        {"left": vl + vw // 2 - 200, "top": vt + vh // 2 - 150, "width": 400, "height": 300})

    engine = FastDefectEngine("auto")
    consultant = Consultant(settings.consultant_model, settings.consultant_4bit)
    win = MainWindow(settings, engine, consultant)
    win.show()

    result = {"frames": 0, "stats": None}

    def on_frame(*args):
        result["frames"] += 1

    def on_stats(st):
        result["stats"] = st

    win.worker.frame_ready.connect(on_frame)
    win.worker.stats.connect(on_stats)

    def finish():
        print("кадров за 3 с:", result["frames"])
        print("статистика:", result["stats"])
        print("кадр в view:", None if win.view._frame is None else win.view._frame.shape)
        print("находок в view:", len(win.view._dets))
        ok = result["frames"] > 0 and win.view._frame is not None
        app.quit()
        sys.exit(0 if ok else 1)

    QTimer.singleShot(3000, finish)
    rc = app.exec()
    win.close()
    print("SMOKE:", "OK" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
