"""Генератор синтетических рентгеновских снимков сварных швов.

Нужен для проверки движка и демонстрации без реального снимка: рисует шумное
поле, светлую полосу валика с неровными краями и «чешуйками», линию сплавления,
а затем раскладывает дефекты с известными координатами (для теста полноты).

Запуск:  python -m xray_loupe.demo [выходная_папка]   (по умолчанию demo_images)
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

_DEFS = ("clean", "pores", "inclusions", "crack", "mixed", "tungsten")


def _blob(img: np.ndarray, cx: float, cy: float, sigma: float, amp: float) -> None:
    """Добавляет гауссово пятнышко (amp < 0 — тёмное)."""
    r = int(4 * sigma) + 1
    x0, x1 = max(0, int(cx) - r), min(img.shape[1], int(cx) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(img.shape[0], int(cy) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += amp * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma)))


def make_weld_frame(w: int = 512, h: int = 384, seed: int = 0, defect: str = "mixed",
                    boxes: bool = False):
    """→ (RGB uint8 кадр, список ground truth [(cx, cy, kind), …]).

    boxes=True → дополнительно список рамок [(x1, y1, x2, y2, kind), …] для обучения.
    """
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.42, dtype=np.float32)
    img += rng.normal(0.0, 0.012, (h, w)).astype(np.float32)

    # --- полоса валика: светлая, с неровными краями и «чешуйками»
    cy0, cy1 = int(h * 0.34), int(h * 0.66)

    def _wavy(base: float) -> np.ndarray:
        n = rng.normal(0.0, 3.0, w).astype(np.float32)
        return base + cv2.GaussianBlur(n.reshape(1, -1), (31, 1), 0).ravel()

    edge_top, edge_bot = _wavy(cy0), _wavy(cy1)
    rows = np.arange(h).reshape(-1, 1)
    band = ((rows >= edge_top.reshape(1, -1)) & (rows <= edge_bot.reshape(1, -1))).astype(np.float32)
    img += 0.20 * band  # валик светлее фона
    xx = np.arange(w, dtype=np.float32) / w * 2 * np.pi * 40.0
    img += band * (0.015 * np.sin(xx).reshape(1, -1))        # чешуйки валика
    edge = np.abs(band - np.roll(band, 1, axis=0)) > 0       # линия сплавления
    img -= 0.07 * edge.astype(np.float32)
    # лёгкое затемнение околошовной зоны
    dist = np.minimum(np.abs(rows - edge_top.reshape(1, -1)), np.abs(rows - edge_bot.reshape(1, -1)))
    img -= 0.03 * np.exp(-dist / 12.0)

    gt: List[Tuple[int, int, str]] = []
    bboxes: List[Tuple[float, float, float, float, str]] = []

    def _place(kind: str, r_min: float, r_max: float, amp: float) -> Tuple[int, int]:
        cx = float(rng.uniform(30, w - 30))
        cy = float(rng.uniform(cy0 + 18, cy1 - 18))  # подальше от линии сплавления
        sigma = float(rng.uniform(r_min, r_max))
        _blob(img, cx, cy, sigma, amp)
        gt.append((int(cx), int(cy), kind))
        r = 3.2 * sigma
        bboxes.append((max(0.0, cx - r), max(0.0, cy - r), min(w - 1.0, cx + r), min(h - 1.0, cy + r), kind))
        return int(cx), int(cy)

    if defect in ("pores", "mixed"):
        for _ in range(int(rng.integers(3, 6))):
            _place("pore", 1.8, 4.5, -float(rng.uniform(0.22, 0.30)))
    if defect in ("inclusions", "mixed"):
        for _ in range(int(rng.integers(1, 4))):
            _place("inclusion", 2.5, 6.0, float(rng.uniform(0.20, 0.28)))
    if defect in ("tungsten", "mixed"):
        _place("tungsten", 1.2, 2.0, float(rng.uniform(0.42, 0.5)))
    if defect in ("crack", "mixed"):
        # трещина: тонкая тёмная ломаная, тянущаяся вдоль шва
        cx, cy = float(rng.uniform(60, w - 120)), float(rng.uniform(cy0 + 20, cy1 - 20))
        gt.append((int(cx), int(cy), "crack"))  # начало ломаной лежит на пути
        x_min, y_min = cx, cy
        x_max, y_max = cx, cy
        length = int(rng.uniform(40, 90))
        angle = float(rng.uniform(-0.35, 0.35))
        for _ in range(length):
            cx += 2.0 * np.cos(angle) + float(rng.normal(0, 1.4))
            cy += 2.0 * np.sin(angle) + float(rng.normal(0, 1.6))
            angle += float(rng.normal(0, 0.18))
            if not (12 < cx < w - 12 and cy0 + 6 < cy < cy1 - 6):
                break
            cv2.line(img, (int(cx), int(cy)), (int(cx) + 1, int(cy)), -0.30, 1)
            x_min, x_max = min(x_min, cx), max(x_max, cx)
            y_min, y_max = min(y_min, cy), max(y_max, cy)
        bboxes.append((max(0.0, x_min - 7), max(0.0, y_min - 7),
                       min(w - 1.0, x_max + 7), min(h - 1.0, y_max + 7), "crack"))

    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img = np.clip(img, 0.0, 1.0)
    rgb = np.ascontiguousarray((img * 255).astype(np.uint8))
    rgb = np.dstack([rgb, rgb, rgb])
    if boxes:
        return rgb, gt, bboxes
    return rgb, gt


def save_demo_images(outdir: str = "demo_images") -> list:
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for i, kind in enumerate(_DEFS):
        frame, _gt = make_weld_frame(seed=100 + i, defect=kind)
        p = os.path.join(outdir, f"weld_{kind}.png")
        Image.fromarray(frame).save(p)
        paths.append(p)
    return paths


def main() -> int:
    outdir = sys.argv[1] if len(sys.argv) > 1 else "demo_images"
    for p in save_demo_images(outdir):
        print("создан:", p)
    print("Откройте любой файл в просмотрщике и выделите его лупой (Ctrl+Alt+R).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
