"""Быстрый GPU-движок: поиск аномалий на снимке через разность гауссиан (DoG).

Это классический алгоритм машинного зрения, а не обученная сеть: он подсвечивает
участки, которые отличаются от фона шва сильнее, чем позволяет шум.
Пайплайн на каждом кадре:

1. серый кадр → CUDA-тензор;
2. DoG на трёх масштабах (мелкие поры → крупные включения), обе полярности;
3. робастная нормировка: медиана и MAD внутри полосы валика → z-карта
   (локальное СКО в окне не годится: аномалия и текстура валика сами раздут
   «шум», и сигнал гаснет — проверено экспериментально, см. selftest);
4. маска полосы сварного валика: вне валика сигнал гасится; «мёртвая зона»
   ±10 px вдоль линии сплавления глушит структурную кромку шва;
5. порог по чувствительности → морфологическое замыкание;
6. связные компоненты (cv2, на CPU — маска маленькая, < 1 мс);
7. классификация: тёмное/светлое, круглое/вытянутое.

Тяжёлые свёртки считаются на видеокарте (см. selftest.py — там же замер).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PORE = "pore"            # тёмное круглое — пора
INCLUSION = "inclusion"  # светлое круглое — шлаковое включение
CRACK = "crack"          # вытянутое — трещина / непровар / подрез
TUNGSTEN = "tungsten"    # очень яркое мелкое — вольфрамовое включение

KIND_LABELS_RU = {
    PORE: "Пора (тёмная)",
    INCLUSION: "Включение (светлое)",
    CRACK: "Трещина / непровар",
    TUNGSTEN: "Вольфрамовое включение",
}

# пары сигм (мелкая, крупная) для DoG: покрывают дефекты от 2 до ~15 px
DOG_SCALES = ((0.8, 2.2), (1.6, 4.5), (3.0, 8.0))

BOX_WINDOW = 21  # окно оценки локального шума


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float          # 0..1 — «сила» аномалии
    kind: str
    source: str = "fast"  # fast | consultant

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def label(self) -> str:
        return KIND_LABELS_RU.get(self.kind, "Аномалия")


# ---------------------------------------------------------------- свёртки

def _gaussian_kernel1d(sigma: float) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(x ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def _sep_gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Гаусс-размытие двумя одномерными свёртками (быстро, края — replicate)."""
    k = _gaussian_kernel1d(sigma).to(x.device)
    r = k.numel() // 2
    xp = F.pad(x, (r, r, 0, 0), mode="replicate")
    x = F.conv2d(xp, k.view(1, 1, 1, -1))
    xp = F.pad(x, (0, 0, r, r), mode="replicate")
    return F.conv2d(xp, k.view(1, 1, -1, 1))


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    p = k // 2
    w = torch.full((1, 1, k, k), 1.0 / (k * k), device=x.device, dtype=x.dtype)
    xp = F.pad(x, (p, p, p, p), mode="replicate")
    return F.conv2d(xp, w)


# ------------------------------------------------- геометрия сварного валика

# ширина «мёртвой зоны» вдоль линии сплавления, px (глушит кромку шва)
DEAD_ZONE_PX = 10


def estimate_weld_band(gray: np.ndarray) -> tuple:
    """Оценка полосы сварного валика.

    → (мягкая маска 0..1 — вес внутри валика, мёртвая зона 0/1 вдоль
    линий сплавления). Если явной полосы нет (снимок обрезан узко / шов
    вертикальный) — маска единичная, мёртвая зона пустая: анализируем весь кадр.
    """
    h, w = gray.shape
    kw = min(61, (w // 2) * 2 + 1)
    prof = cv2.boxFilter(gray, ddepth=-1, ksize=(kw, 1), normalize=True).mean(axis=1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 15), 0).ravel()
    med = float(np.median(prof))
    dev = prof - med
    peak = int(np.argmax(np.abs(dev)))
    sign = 1.0 if dev[peak] > 0 else -1.0
    depth = abs(float(dev[peak]))  # валик может быть светлее или темнее фона (негатив)
    scale = float(np.percentile(np.abs(prof - med), 95)) + 1e-6
    full = np.ones((h, w), dtype=np.float32)
    if depth / scale < 0.8:  # полоса не выражена — весь кадр
        return full, np.zeros((h, w), dtype=np.float32)
    rows = np.where(dev * sign >= depth * 0.35)[0]
    if rows.size == 0:
        return full, np.zeros((h, w), dtype=np.float32)
    r0, r1 = int(rows.min()), int(rows.max())
    bh = r1 - r0
    if bh < 5 or bh > 0.9 * h:
        return full, np.zeros((h, w), dtype=np.float32)
    margin = 0.15 * bh  # запас на линию сплавления и усиление валика
    r0s = max(0, int(r0 - margin))
    r1s = min(h - 1, int(r1 + margin))
    mask = np.zeros((h, w), dtype=np.float32)
    mask[r0s:r1s + 1, :] = 1.0
    soft = cv2.GaussianBlur(mask, (0, 0), 3.0)  # мягкие края, чтобы не резать дефекты на границе

    dead = np.zeros((h, w), dtype=np.float32)
    for r in (r0, r1):
        dead[max(0, r - DEAD_ZONE_PX):min(h, r + DEAD_ZONE_PX + 1), :] = 1.0
    return soft, dead


# ---------------------------------------------------------------- движок

class FastDefectEngine:
    """detect(frame_rgb, sensitivity, min_px) -> (список Detection, z-карта 0..1, мс)."""

    def __init__(self, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._warmup()

    def _warmup(self) -> None:
        """Прогрев CUDA-ядер, чтобы первый кадр не тормозил на секунды."""
        try:
            dummy = torch.zeros((1, 1, 64, 64), device=self.device)
            for s1, s2 in DOG_SCALES:
                _sep_gauss(dummy, s1)
                _sep_gauss(dummy, s2)
            _box(dummy, BOX_WINDOW)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        except Exception as e:  # pragma: no cover
            print("[engine] прогрев не удался:", e)

    def device_name(self) -> str:
        if self.device.type == "cuda":
            return f"CUDA: {torch.cuda.get_device_name(0)}"
        return "CPU"

    def detect(
        self,
        frame_rgb: np.ndarray,
        sensitivity: float = 0.5,
        min_px: int = 9,
    ) -> Tuple[List[Detection], np.ndarray, float]:
        t0 = time.perf_counter()
        if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[0] < 16 or frame_rgb.shape[1] < 16:
            return [], np.zeros((1, 1), dtype=np.float32), 0.0

        g = frame_rgb.astype(np.float32)
        gray = (0.299 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 2]) / 255.0
        band_soft, dead = estimate_weld_band(gray)

        x = torch.from_numpy(np.ascontiguousarray(gray)).to(self.device)[None, None]
        band_t = torch.from_numpy(np.ascontiguousarray(band_soft)).to(self.device)[None, None]
        dead_t = torch.from_numpy(np.ascontiguousarray(dead)).to(self.device)[None, None]
        band_w = (0.3 + 0.7 * band_t) * (1.0 - dead_t)  # вне валика и на кромке сигнал гасится
        band_hard = (band_t > 0.9).flatten()
        h, w = gray.shape

        # 1–3: DoG на трёх масштабах, робастная нормировка, выбор масштаба по максимуму
        signed = torch.zeros_like(x)          # знаковая z-карта (тёмное < 0, светлое > 0)
        zabs = torch.zeros_like(x)            # |z| доминирующего масштаба
        for s1, s2 in DOG_SCALES:
            dog = _sep_gauss(x, s1) - _sep_gauss(x, s2)
            vals = dog.flatten()[band_hard]
            if vals.numel() >= 64:
                med = vals.median()
                sigma = 1.4826 * (vals - med).abs().median() + 1e-4
            else:
                med = dog.median()
                sigma = 1.4826 * (dog - med).abs().median() + 1e-4
            z = (dog - med) / sigma
            upd = z.abs() > zabs
            signed = torch.where(upd, z, signed)
            zabs = torch.maximum(zabs, z.abs())

        signed = signed * band_w
        wabs = zabs * band_w

        # 4: гистерезисный порог (чувствительность 0..1 → порог z 12..4).
        # Сильный порог отсекает шум, слабый удерживает продолжение трещин:
        # компонент слабой маски оставляем, только если в нём есть сильные пиксели.
        threshold = 4.0 + 8.0 * (1.0 - float(np.clip(sensitivity, 0.0, 1.0)))
        strong = (wabs > threshold).float()
        weak = (wabs > 0.35 * threshold).float()

        # 5: морфологическое замыкание — склеить разорванные трещины
        def _close(m: torch.Tensor) -> torch.Tensor:
            m = F.max_pool2d(m, 3, 1, 1)
            return -F.max_pool2d(-m, 3, 1, 1)

        weak_np = (_close(weak)[0, 0] > 0.5).to(torch.uint8).cpu().numpy()
        strong_np = (_close(strong)[0, 0] > 0.5).to(torch.uint8).cpu().numpy() > 0

        signed_np = signed[0, 0].cpu().numpy()
        wabs_np = wabs[0, 0].cpu().numpy()

        # 6: связные компоненты на CPU (по слабой маске, фильтр по сильным пикселям)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(weak_np, connectivity=8)
        keep = np.zeros(num, dtype=bool)
        if num > 1:
            hit_labels = np.unique(labels[strong_np])
            hit_labels = hit_labels[hit_labels > 0]
            keep[hit_labels] = True

        dets: List[Detection] = []
        for i in range(1, num):
            if not keep[i]:
                continue
            x0, y0, bw, bh, area = stats[i]
            if area < min_px:
                continue
            if bw > 0.6 * w or bh > 0.6 * h:
                continue  # слишком крупная структура (граница валика и т.п.) — не дефект
            if x0 <= 0 or y0 <= 0 or x0 + bw >= w or y0 + bh >= h:
                continue  # обрезанный по краю кадра компонент — чаще артефакт
            comp = labels[y0:y0 + bh, x0:x0 + bw] == i
            fill = area / max(1.0, float(bw * bh))
            if fill < 0.18:
                continue  # рыхлое пятно из текстуры, а не компактный дефект
            mean_z = float(signed_np[y0:y0 + bh, x0:x0 + bw][comp].mean())
            peak = float(wabs_np[y0:y0 + bh, x0:x0 + bw][comp].max())

            ys, xs = np.nonzero(comp)
            elong = max(bw, bh) / max(1.0, min(bw, bh))
            if xs.size >= 3:
                (_, _), (rw, rh), _ = cv2.minAreaRect(
                    np.column_stack((xs.astype(np.float32), ys.astype(np.float32))))
                elong = max(elong, max(rw, rh) / max(1.0, min(rw, rh)))

            if mean_z < 0:  # тёмный дефект
                kind = CRACK if elong >= 2.5 else PORE
            else:
                if elong < 2.0 and area <= 120 and peak > 1.6 * threshold:
                    kind = TUNGSTEN
                elif elong >= 2.5:
                    kind = CRACK  # светлый вытянутый: непровар / подрез
                else:
                    kind = INCLUSION

            score = float(np.clip((peak - threshold) / (2.0 * threshold), 0.05, 1.0))
            dets.append(Detection(int(x0), int(y0), int(bw), int(bh), score, kind))
            if len(dets) >= 200:  # страховка от лавины шума на максимальной чувствительности
                break

        dets.sort(key=lambda d: d.score, reverse=True)

        # z-карта для тепловой карты: нормируем на двойной порог
        zmap = np.clip(wabs_np / (2.0 * threshold), 0.0, 1.0).astype(np.float32)
        detect_ms = (time.perf_counter() - t0) * 1000.0
        return dets, zmap, detect_ms
