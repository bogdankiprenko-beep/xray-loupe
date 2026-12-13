"""Диалог дообучения YOLO-детектора: данные, запуск, прогресс."""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
    QPushButton, QSpinBox, QVBoxLayout,
)

from .config import default_trained_weights
from .train import CLASSES, _write_label, train_model, user_dir


class _TrainWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, epochs: int, include_user: bool, n_train: int, n_val: int):
        super().__init__()
        self._args = (epochs, include_user, n_train, n_val)

    def run(self) -> None:
        try:
            epochs, include_user, n_train, n_val = self._args
            path = train_model(
                epochs=epochs, include_user=include_user,
                n_train=n_train, n_val=n_val,
                progress=lambda e, t, m: self.progress.emit(e, t, m),
            )
            self.finished.emit(path)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class TrainingDialog(QDialog):
    """Сбор данных, запуск обучения и показ прогресса."""

    weights_ready = Signal(str)

    def __init__(self, parent=None, weights: str = "",
                 frame_provider: Optional[Callable[[], Optional[np.ndarray]]] = None):
        super().__init__(parent)
        self.setWindowTitle("Дообучение нейро-детектора (YOLO)")
        self.setMinimumWidth(620)
        self._weights = weights
        self._frame_provider = frame_provider
        self._thread: Optional[QThread] = None
        self._fast = None

        lay = QVBoxLayout(self)
        info = QLabel(
            "Модель дефектов обучается на синтетических снимках и на ваших размеченных кадрах.\n\n"
            f"Папка данных: {user_dir()}\n"
            "  images/ — снимки (png/jpg), labels/ — разметка YOLO (.txt):\n"
            "  строка «класс cx cy w h» в долях 0..1.\n"
            f"Классы: 0 — {CLASSES[0]}, 1 — {CLASSES[1]}, 2 — {CLASSES[2]}, 3 — {CLASSES[3]}.\n\n"
            "Совет: нажмите «Сохранить текущий кадр» — программа положит кадр и\n"
            "черновую разметку от быстрого движка; поправьте её в любом редакторе\n"
            "(LabelImg, CVAT) и запустите дообучение."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        row = QHBoxLayout()
        self.btn_open = QPushButton("Открыть папку данных")
        self.btn_save_frame = QPushButton("Сохранить текущий кадр")
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_save_frame)
        lay.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Эпох обучения:"))
        self.sp_epochs = QSpinBox()
        self.sp_epochs.setRange(1, 300)
        self.sp_epochs.setValue(30)
        row.addWidget(self.sp_epochs)
        self.cb_synth = QCheckBox("Добавить синтетику")
        self.cb_synth.setChecked(True)
        row.addWidget(self.cb_synth)
        row.addStretch(1)
        lay.addLayout(row)

        self.btn_start = QPushButton("Начать дообучение")
        lay.addWidget(self.btn_start)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        lay.addWidget(self.bar)
        self.lbl = QLabel("Готов к запуску.")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)

        self.btn_open.clicked.connect(self._open_user_dir)
        self.btn_save_frame.clicked.connect(self._save_frame)
        self.btn_start.clicked.connect(self._start)

    # ---------------------------------------------------------------- действия

    def _open_user_dir(self) -> None:
        d = user_dir()
        os.makedirs(os.path.join(d, "images"), exist_ok=True)
        os.makedirs(os.path.join(d, "labels"), exist_ok=True)
        try:
            os.startfile(d)  # type: ignore[attr-defined]
        except Exception as e:
            QMessageBox.information(self, "Папка данных", f"{d}\n\n(открыть не удалось: {e})")

    def _save_frame(self) -> None:
        frame = self._frame_provider() if self._frame_provider else None
        if frame is None:
            QMessageBox.warning(self, "Нет кадра", "Сначала выберите область и дождитесь кадра.")
            return
        d = user_dir()
        img_dir, lbl_dir = os.path.join(d, "images"), os.path.join(d, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        stem = time.strftime("frame_%Y%m%d_%H%M%S")
        h, w = frame.shape[:2]
        Image.fromarray(frame).save(os.path.join(img_dir, stem + ".png"))
        boxes = []
        try:
            if self._fast is None:
                from .engines.fast import FastDefectEngine
                self._fast = FastDefectEngine("auto")
            dets, _, _ = self._fast.detect(frame, 0.5, 9)
            boxes = [(x.x, x.y, x.x + x.w, x.y + x.h, x.kind) for x in dets]
        except Exception:
            pass
        _write_label(os.path.join(lbl_dir, stem + ".txt"), boxes, w, h)
        self.lbl.setText(f"Сохранено: images/{stem}.png (+ черновая разметка). "
                         "Проверьте и поправьте разметку перед обучением.")

    def _start(self) -> None:
        if self._thread is not None:
            return
        self.btn_start.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_save_frame.setEnabled(False)
        self.sp_epochs.setEnabled(False)
        self.cb_synth.setEnabled(False)
        self.bar.setValue(0)
        self.lbl.setText("Подготовка данных…")

        self._thread = QThread(self)
        self._worker = _TrainWorker(self.sp_epochs.value(), self.cb_synth.isChecked(), 500, 100)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

    # ---------------------------------------------------------------- сигналы

    def _on_progress(self, epoch: int, total: int, msg: str) -> None:
        self.bar.setValue(int(100 * epoch / max(1, total)))
        self.lbl.setText(msg)

    def _on_done(self, path: str) -> None:
        self.bar.setValue(100)
        self.lbl.setText(f"Готово: {path}")
        self.btn_start.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.btn_save_frame.setEnabled(True)
        self.sp_epochs.setEnabled(True)
        self.cb_synth.setEnabled(True)
        self.weights_ready.emit(path)
        QMessageBox.information(self, "Дообучение завершено",
                                f"Модель сохранена:\n{path}\n\nНейро-детектор включён.")

    def _on_fail(self, msg: str) -> None:
        self.lbl.setText("Ошибка: " + msg)
        self.btn_start.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.btn_save_frame.setEnabled(True)
        self.sp_epochs.setEnabled(True)
        self.cb_synth.setEnabled(True)
        QMessageBox.critical(self, "Ошибка обучения", msg)

    def _cleanup_thread(self) -> None:
        if self._thread is not None:
            try:
                self._worker.deleteLater()
            except Exception:
                pass
            self._thread.deleteLater()
            self._thread = None

    def closeEvent(self, ev) -> None:
        if self._thread is not None:
            QMessageBox.information(self, "Обучение идёт",
                                    "Дождитесь окончания обучения.")
            ev.ignore()
            return
        super().closeEvent(ev)
