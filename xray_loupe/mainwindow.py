"""Главное окно лупы: виджет-лупа + панель управления + рабочий поток захвата/анализа."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QMessageBox, QPushButton, QSlider, QSpinBox, QTextBrowser,
    QVBoxLayout, QWidget,
)

from . import snapshot, winutil
from .capture import MSSCapture, Region
from .config import Settings, snapshots_dir
from .consultant import Consultant, ConsultantResult
from .engines.fast import Detection, FastDefectEngine
from .overlay import RegionFrame, RegionPicker
from .view import LoupeView


# ============================================================ рабочий поток

class Worker(QObject):
    """Цикл «захват → анализ → сигнал». Живёт в отдельном QThread."""

    frame_ready = Signal(object, object, object)  # frame np.ndarray, [Detection], zmap
    stats = Signal(dict)
    error = Signal(str)

    def __init__(self, engine: FastDefectEngine, settings: Settings, trained_weights: str = ""):
        super().__init__()
        self._fast = engine
        self._trained = None
        self._trained_weights = trained_weights
        self._kind = settings.detector
        self._sens = float(settings.sensitivity)
        self._minpx = int(settings.min_defect_px)
        self._fps_cap = int(settings.fps_cap)
        self._region: Optional[Region] = None
        self._capture: Optional[MSSCapture] = None
        self._paused = False
        self._dirty = False          # пересчитать на стоп-кадре (изменились параметры)
        self._running = True
        self._last: Optional[tuple] = None
        self._fps = 0.0
        self._last_stats_t = 0.0

    # --- слоты (вызываются через очередь из GUI-потока)
    def _current(self):
        if self._kind == "trained":
            if self._trained is None:
                try:
                    from .engines.trained import YoloDefectEngine
                    self._trained = YoloDefectEngine(self._trained_weights)
                except Exception as e:
                    self.error.emit(f"Нейро-детектор недоступен: {e}")
                    self._kind = "fast"
        return self._trained if self._kind == "trained" else self._fast

    def set_detector(self, kind: str) -> None:
        self._kind = "trained" if kind == "trained" else "fast"
        self._dirty = True

    def reset_trained(self) -> None:
        self._trained = None
        self._dirty = True

    def set_region(self, region: Region) -> None:
        self._region = region
        self._capture = None  # пересоздаём под новую геометрию
        if self._paused:
            self._last = None
            self._dirty = False

    def set_params(self, sensitivity: float, min_px: int) -> None:
        self._sens = float(sensitivity)
        self._minpx = int(min_px)
        self._dirty = True

    def set_fps_cap(self, cap: int) -> None:
        self._fps_cap = max(1, int(cap))

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._dirty = True

    def stop(self) -> None:
        self._running = False

    def last_frame(self) -> Optional[np.ndarray]:
        return self._last[0] if self._last else None

    # --- цикл
    def run(self) -> None:
        while self._running:
            t0 = time.perf_counter()
            try:
                if not self._paused:
                    if self._region is None:
                        time.sleep(0.05)
                        continue
                    if self._capture is None:
                        self._capture = MSSCapture(self._region)
                    frame = self._capture.grab()
                    cap_ms = (time.perf_counter() - t0) * 1000.0
                    dets, zmap, det_ms = self._current().detect(frame, self._sens, self._minpx)
                    self._last = (frame, dets, zmap)
                    self.frame_ready.emit(frame, dets, zmap)
                    self._fps = 0.9 * self._fps + 0.1 * (1000.0 / max(1e-3, (time.perf_counter() - t0) * 1000.0))
                    self._maybe_stats(cap_ms, det_ms)
                    dt = (1.0 / max(1, self._fps_cap)) - (time.perf_counter() - t0)
                    if dt > 0:
                        time.sleep(dt)
                else:
                    if self._dirty and self._last is not None:
                        frame = self._last[0]
                        dets, zmap, det_ms = self._current().detect(frame, self._sens, self._minpx)
                        self._last = (frame, dets, zmap)
                        self.frame_ready.emit(frame, dets, zmap)
                    self._dirty = False
                    time.sleep(0.05)
            except Exception as e:  # захват/анализ не должны ронять поток
                self.error.emit(f"{type(e).__name__}: {e}")
                self._capture = None
                time.sleep(0.5)

    def _maybe_stats(self, cap_ms: float, det_ms: float) -> None:
        now = time.perf_counter()
        if now - self._last_stats_t >= 0.5:
            self._last_stats_t = now
            self.stats.emit({
                "fps": round(self._fps, 1),
                "capture_ms": round(cap_ms, 1),
                "detect_ms": round(det_ms, 1),
                "device": self._current().device_name(),
            })


# ============================================================ ранер задач

class FnRunner(QObject):
    """Запускает произвольную функцию в своём QThread (для консультанта)."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.finished.emit(self._fn())
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


# ============================================================ главное окно

class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, engine: FastDefectEngine, consultant: Consultant):
        super().__init__()
        self.settings = settings
        self.engine = engine
        self.consultant = consultant
        self._last_frame: Optional[np.ndarray] = None
        self._last_dets: list = []
        self._consult_thread: Optional[QThread] = None
        self._list_sig: Optional[tuple] = None

        self.setWindowTitle("ИИ-лупа дефектоскописта — XRayLoupe")
        if settings.window_size:
            self.resize(int(settings.window_size[0]), int(settings.window_size[1]))
        else:
            self.resize(1100, 660)

        # ---- центральный вид: лупа + правая панель
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.view = LoupeView()
        lay.addWidget(self.view, 1)

        panel = QWidget()
        panel.setFixedWidth(max(300, min(520, int(settings.panel_width))))
        self._build_panel(panel)
        lay.addWidget(panel)
        self.setCentralWidget(central)

        # ---- рамка области поверх экрана
        self.region_frame = RegionFrame()
        self.region_frame.region_changed.connect(self._on_region_dragged)

        # ---- рабочий поток
        self.worker = Worker(engine, settings, settings.trained_weights)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.stats.connect(self._on_stats)
        self.worker.error.connect(self._on_worker_error)
        self.thread.start()

        # ---- горячие клавиши окна (глобальная — только Ctrl+Alt+R, см. hotkeys.py)
        for seq, fn in (
            ("Ctrl+Alt+R", self.new_region),
            ("Space", self.toggle_pause),
            ("Return", self.ask_consultant),
            ("Enter", self.ask_consultant),
            ("S", self.save_snapshot),
            ("H", self.toggle_heatmap),
            ("+", lambda: self.view.set_zoom(self.view.zoom() * 1.25)),
            ("-", lambda: self.view.set_zoom(self.view.zoom() / 1.25)),
        ):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(fn)

        self.view.zoom_changed.connect(self._on_view_zoom)
        self._apply_settings_to_ui()

        # регион из прошлой сессии или предложение выбрать
        if settings.region:
            self._apply_region(Region.from_dict(settings.region))
        else:
            self.new_region()

    # ------------------------------------------------------------ панель

    def _build_panel(self, panel: QWidget) -> None:
        col = QVBoxLayout(panel)
        col.setContentsMargins(10, 10, 10, 10)
        col.setSpacing(8)

        # статус
        gb = QGroupBox("Статус")
        v = QVBoxLayout(gb)
        self.lbl_device = QLabel("Устройство: …")
        self.lbl_fps = QLabel("FPS: —")
        self.lbl_timing = QLabel("Захват: — мс · Анализ: — мс")
        for w in (self.lbl_device, self.lbl_fps, self.lbl_timing):
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.addWidget(w)
        col.addWidget(gb)

        # кнопки
        row = QHBoxLayout()
        self.btn_region = QPushButton("Новая область\n(Ctrl+Alt+R)")
        self.btn_pause = QPushButton("Стоп-кадр\n(Space)")
        self.btn_pause.setCheckable(True)
        self.btn_save = QPushButton("Сохранить\n(S)")
        for b in (self.btn_region, self.btn_pause, self.btn_save):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(b)
        col.addLayout(row)
        self.btn_region.clicked.connect(self.new_region)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_save.clicked.connect(self.save_snapshot)

        # параметры движка
        gb = QGroupBox("Детектор")
        v = QVBoxLayout(gb)
        row = QHBoxLayout()
        row.addWidget(QLabel("Чувствительность:"))
        self.sl_sens = QSlider(Qt.Orientation.Horizontal)
        self.sl_sens.setRange(0, 100)
        self.sl_sens.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.lbl_sens = QLabel()
        row.addWidget(self.sl_sens)
        row.addWidget(self.lbl_sens)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Мин. размер, px²:"))
        self.sp_min = QSpinBox()
        self.sp_min.setRange(1, 4000)
        self.sp_min.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.sp_min)
        row.addWidget(QLabel("FPS:"))
        self.sp_fps = QSpinBox()
        self.sp_fps.setRange(5, 60)
        self.sp_fps.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.sp_fps)
        v.addLayout(row)
        self.cb_heat = QCheckBox("Тепловая карта (H)")
        self.cb_heat.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        v.addWidget(self.cb_heat)

        row = QHBoxLayout()
        self.cb_trained = QCheckBox("Нейро-детектор (YOLO)")
        self.cb_trained.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_train = QPushButton("Дообучение…")
        self.btn_train.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.cb_trained, 1)
        row.addWidget(self.btn_train)
        v.addLayout(row)
        self.cb_trained.toggled.connect(self._on_detector_changed)
        self.btn_train.clicked.connect(self.open_training)
        col.addWidget(gb)

        self.sl_sens.valueChanged.connect(self._on_sens_changed)
        self.sp_min.valueChanged.connect(self._on_min_changed)
        self.sp_fps.valueChanged.connect(self._on_fps_changed)
        self.cb_heat.toggled.connect(self._on_heat_changed)

        # находки
        gb = QGroupBox("Находки детектора")
        v = QVBoxLayout(gb)
        self.lbl_dets = QLabel("—")
        v.addWidget(self.lbl_dets)
        self.list_dets = QListWidget()
        self.list_dets.setMaximumHeight(140)
        v.addWidget(self.list_dets)
        col.addWidget(gb)

        # консультант
        gb = QGroupBox("Нейро-консультант (Enter)")
        v = QVBoxLayout(gb)
        self.btn_consult = QPushButton("Спросить консультанта")
        self.btn_consult.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.lbl_consult = QLabel("Готов помочь по стоп-кадру.")
        self.lbl_consult.setWordWrap(True)
        self.txt_summary = QTextBrowser()
        self.txt_summary.setMaximumHeight(120)
        self.list_consult = QListWidget()
        self.list_consult.setMaximumHeight(100)
        v.addWidget(self.btn_consult)
        v.addWidget(self.lbl_consult)
        v.addWidget(self.txt_summary)
        v.addWidget(self.list_consult)
        col.addWidget(gb)
        self.btn_consult.clicked.connect(self.ask_consultant)

        col.addStretch(1)

    def _apply_settings_to_ui(self) -> None:
        self.sl_sens.blockSignals(True)
        self.sl_sens.setValue(round(self.settings.sensitivity * 100))
        self.sl_sens.blockSignals(False)
        self.lbl_sens.setText(f"{self.settings.sensitivity:.2f}")
        self.sp_min.blockSignals(True)
        self.sp_min.setValue(self.settings.min_defect_px)
        self.sp_min.blockSignals(False)
        self.sp_fps.blockSignals(True)
        self.sp_fps.setValue(self.settings.fps_cap)
        self.sp_fps.blockSignals(False)
        self.cb_heat.blockSignals(True)
        self.cb_heat.setChecked(self.settings.show_heatmap)
        self.cb_heat.blockSignals(False)
        self.view.set_heatmap(self.settings.show_heatmap)
        self.view.set_zoom(float(self.settings.zoom))
        if self.settings.show_heatmap:
            self.view.set_heatmap(True)

        from .engines.trained import is_available
        avail = is_available(self.settings.trained_weights)
        if not avail:
            self.settings.detector = "fast"
        self.cb_trained.blockSignals(True)
        self.cb_trained.setChecked(self.settings.detector == "trained")
        self.cb_trained.setEnabled(avail)
        self.cb_trained.blockSignals(False)
        self.cb_trained.setToolTip(
            "Обученный YOLO-детектор дефектов" if avail
            else "Сначала выполните «Дообучение…», чтобы обучить модель")

    # ------------------------------------------------------------ слоты UI

    def _on_sens_changed(self, v: int) -> None:
        self.settings.sensitivity = v / 100.0
        self.lbl_sens.setText(f"{self.settings.sensitivity:.2f}")
        self.worker.set_params(self.settings.sensitivity, self.settings.min_defect_px)

    def _on_min_changed(self, v: int) -> None:
        self.settings.min_defect_px = int(v)
        self.worker.set_params(self.settings.sensitivity, self.settings.min_defect_px)

    def _on_fps_changed(self, v: int) -> None:
        self.settings.fps_cap = int(v)
        self.worker.set_fps_cap(self.settings.fps_cap)

    def _on_heat_changed(self, on: bool) -> None:
        self.settings.show_heatmap = bool(on)
        self.view.set_heatmap(on)

    def _on_detector_changed(self, on: bool) -> None:
        self.settings.detector = "trained" if on else "fast"
        self.worker.set_detector(self.settings.detector)
        self.settings.save()
        self.statusBar().showMessage(
            "Активен обученный детектор (YOLO)" if on else "Активен быстрый движок", 4000)

    def open_training(self) -> None:
        from .training_ui import TrainingDialog
        dlg = TrainingDialog(self, weights=self.settings.trained_weights,
                             frame_provider=lambda: self._last_frame)
        dlg.weights_ready.connect(self._on_weights_ready)
        dlg.exec()

    def _on_weights_ready(self, path: str) -> None:
        self.settings.trained_weights = ""
        self.settings.detector = "trained"
        self.worker.reset_trained()
        self.worker.set_detector("trained")
        self.cb_trained.blockSignals(True)
        self.cb_trained.setChecked(True)
        self.cb_trained.setEnabled(True)
        self.cb_trained.blockSignals(False)
        self.settings.save()
        self.statusBar().showMessage(f"Модель обновлена: {path}", 8000)

    def _on_view_zoom(self, z: float) -> None:
        self.settings.zoom = z

    def _on_frame(self, frame, dets, zmap) -> None:
        self._last_frame = frame
        self._last_dets = dets
        self.view.set_frame(frame, dets, zmap)
        sig = tuple((d.kind, d.x, d.y, d.w, d.h, round(d.score, 2)) for d in dets)
        if sig != self._list_sig:
            self._list_sig = sig
            self.list_dets.clear()
            for i, d in enumerate(dets, 1):
                self.list_dets.addItem(f"{i}. {d.label} — {round(d.score * 100)}%  ({d.x}, {d.y}) {d.w}×{d.h}")
            self.lbl_dets.setText(f"Найдено: {len(dets)}")

    def _on_stats(self, st: dict) -> None:
        self.lbl_device.setText(f"Устройство: {st['device']}")
        self.lbl_fps.setText(f"FPS: {st['fps']}")
        self.lbl_timing.setText(f"Захват: {st['capture_ms']} мс · Анализ: {st['detect_ms']} мс")

    def _on_worker_error(self, msg: str) -> None:
        self.statusBar().showMessage(f"Ошибка потока захвата: {msg}", 6000)

    # ------------------------------------------------------------ область

    def new_region(self) -> None:
        picker = RegionPicker()
        picker.picked.connect(self._on_region_picked)
        picker.cancelled.connect(lambda: self.statusBar().showMessage("Выбор области отменён", 3000))
        picker.show_picker()

    def _on_region_picked(self, region: Region) -> None:
        region = Region.from_dict(winutil.clamp_region(region.to_dict()))
        self._apply_region(region)
        self.settings.region = region.to_dict()
        self.settings.save()

    def _on_region_dragged(self, region: Region) -> None:
        """Область перетащили за ручку рамки."""
        region = Region.from_dict(winutil.clamp_region(region.to_dict()))
        self._apply_region(region)
        self.settings.region = region.to_dict()
        self.settings.save()

    def _apply_region(self, region: Region) -> None:
        self.worker.set_region(region)
        self.region_frame.set_region(region)
        self.statusBar().showMessage(
            f"Область: {region.left}, {region.top} — {region.width}×{region.height} px", 5000)

    # ------------------------------------------------------------ пауза / снимок

    def toggle_pause(self) -> None:
        paused = not self.btn_pause.isChecked()
        self.btn_pause.setChecked(paused)
        self.worker.set_paused(paused)
        self.view.set_paused(paused)

    def toggle_heatmap(self) -> None:
        self.cb_heat.setChecked(not self.cb_heat.isChecked())

    def save_snapshot(self) -> None:
        if self._last_frame is None:
            self.statusBar().showMessage("Нечего сохранять — сначала выберите область", 4000)
            return
        consult = getattr(self, "_last_consult", None)
        paths = snapshot.save_snapshot(
            snapshots_dir(), self._last_frame, self._last_dets,
            self.settings.region or {}, getattr(consult, "summary", None),
        )
        self.statusBar().showMessage(f"Сохранено: {paths['annotated']}", 10000)

    # ------------------------------------------------------------ консультант

    def ask_consultant(self) -> None:
        if self._consult_thread is not None:
            self.statusBar().showMessage("Консультант ещё думает…", 3000)
            return
        if self._last_frame is None:
            self.statusBar().showMessage("Сначала выберите область", 4000)
            return
        if not self.consultant.is_cached():
            answer = QMessageBox.question(
                self, "Загрузка модели",
                "Модель консультанта не скачана (Qwen3-VL-2B, ~4.4 ГБ).\n"
                "Скачать сейчас с Hugging Face и загрузить в видеопамять?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.btn_consult.setEnabled(False)
        self.lbl_consult.setText("Подготовка…")

        frame_copy = np.array(self._last_frame, copy=True)
        fn = lambda: self.consultant.analyze(frame_copy)  # noqa: E731
        self.consultant.loading.connect(self.lbl_consult.setText)

        self._consult_thread = QThread(self)
        runner = FnRunner(fn)
        runner.moveToThread(self._consult_thread)
        self._consult_thread.started.connect(runner.run)
        runner.finished.connect(self._on_consult_done)
        runner.failed.connect(self._on_consult_fail)
        runner.finished.connect(self._consult_thread.quit)
        runner.failed.connect(self._consult_thread.quit)
        self._consult_thread.finished.connect(runner.deleteLater)
        self._consult_thread.finished.connect(self._consult_thread.deleteLater)
        self._consult_thread.finished.connect(lambda: setattr(self, "_consult_thread", None))
        self._consult_thread.start()

    def _on_consult_done(self, result: ConsultantResult) -> None:
        self.btn_consult.setEnabled(True)
        self._last_consult = result
        self.view.set_consultant(result.defects)
        self.txt_summary.setPlainText(result.summary or "(пустой ответ модели)")
        self.list_consult.clear()
        for i, d in enumerate(result.defects, 1):
            self.list_consult.addItem(f"{i}. {d.label} — {round(d.confidence * 100)}%  ({d.x}, {d.y}) {d.w}×{d.h}")
        self.lbl_consult.setText(f"Готово за {result.elapsed_ms / 1000:.1f} с · {result.model}")
        try:
            self.consultant.loading.disconnect(self.lbl_consult.setText)
        except (RuntimeError, TypeError):
            pass

    def _on_consult_fail(self, msg: str) -> None:
        self.btn_consult.setEnabled(True)
        self.lbl_consult.setText(f"Ошибка: {msg}")
        try:
            self.consultant.loading.disconnect(self.lbl_consult.setText)
        except (RuntimeError, TypeError):
            pass

    # ------------------------------------------------------------ прочее

    def set_hotkeys_unavailable(self) -> None:
        self.statusBar().showMessage(
            "Глобальная клавиша Ctrl+Alt+R недоступна (нет библиотеки keyboard) — "
            "используйте кнопку «Новая область»", 12000)

    def closeEvent(self, ev) -> None:
        self.settings.zoom = self.view.zoom()
        self.settings.window_size = [self.width(), self.height()]
        self.settings.save()
        self.region_frame.hide_frame()
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(3000)
        self.consultant.unload()
        super().closeEvent(ev)
