"""Обученный детектор дефектов на YOLO (Ultralytics).

Интерфейс совпадает с FastDefectEngine: detect(frame_rgb, sensitivity, min_px)
→ (список Detection, zmap 0..1, мс). Модель — models/weld_yolo.pt, обучается
и дообучается через xray_loupe.train (или кнопку «Дообучение» в интерфейсе).
"""

from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

import numpy as np

from ..config import default_trained_weights
from .fast import CRACK, INCLUSION, PORE, TUNGSTEN, Detection

_NAME_MAP = {
    "pore": PORE, "porosity": PORE, "пора": PORE,
    "inclusion": INCLUSION, "slag": INCLUSION, "включение": INCLUSION,
    "crack": CRACK, "lack_of_penetration": CRACK, "непровар": CRACK, "трещина": CRACK,
    "tungsten": TUNGSTEN, "вольфрам": TUNGSTEN,
}


def _normalize_kind(name: str) -> str:
    key = str(name).strip().lower()
    if key in _NAME_MAP:
        return _NAME_MAP[key]
    for token, kind in _NAME_MAP.items():
        if token in key:
            return kind
    return PORE


def weights_path(custom: str = "") -> str:
    return custom or default_trained_weights()


def is_available(custom: str = "") -> bool:
    """Есть ли веса и установлен ли ultralytics (без тяжёлого импорта)."""
    if not os.path.isfile(weights_path(custom)):
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("ultralytics") is not None
    except Exception:
        return False


class YoloDefectEngine:
    """Обёртка YOLO с тем же API, что и быстрый движок."""

    def __init__(self, weights: str = "", device: str = "auto"):
        from ultralytics import YOLO  # тяжёлый импорт — только при использовании

        path = weights_path(weights)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Нет обученных весов: {path}\nСначала выполните дообучение.")
        self.weights = path
        if device == "auto":
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._model = YOLO(path)
        self._names = getattr(self._model, "names", {}) or {}

    def device_name(self) -> str:
        return f"YOLO ({'CUDA' if self.device != 'cpu' else 'CPU'})"

    def detect(self, frame_rgb: np.ndarray, sensitivity: float = 0.5,
               min_px: int = 9) -> Tuple[List[Detection], np.ndarray, float]:
        t0 = time.perf_counter()
        if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[0] < 16:
            return [], np.zeros((1, 1), dtype=np.float32), 0.0
        h, w = frame_rgb.shape[:2]
        bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        conf = float(np.clip(0.60 - 0.45 * float(np.clip(sensitivity, 0.0, 1.0)), 0.10, 0.70))
        res = self._model.predict(bgr, conf=conf, imgsz=640, device=self.device, verbose=False)
        dets: List[Detection] = []
        if res:
            r = res[0]
            boxes = getattr(r, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                scores = boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), c, sc in zip(xyxy, cls, scores):
                    bw, bh = int(x2 - x1), int(y2 - y1)
                    if bw * bh < max(1, int(min_px)):
                        continue
                    name = self._names.get(int(c), str(c)) if isinstance(self._names, dict) else str(c)
                    dets.append(Detection(int(x1), int(y1), bw, bh, float(sc),
                                          _normalize_kind(name), source="yolo"))
        dets.sort(key=lambda d: d.score, reverse=True)
        zmap = np.zeros((h, w), dtype=np.float32)
        return dets, zmap, (time.perf_counter() - t0) * 1000.0
