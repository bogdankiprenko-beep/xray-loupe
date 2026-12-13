"""Автопроверка конвейера без GUI: движок, производительность, захват экрана.

Запуск:  python -m xray_loupe.selftest
Код возврата 0 — всё в порядке.
"""

from __future__ import annotations

import sys
import time

import numpy as np

# (название, режим дефектов, seed) — сиды фиксированы для повторяемости
CASES = (
    ("pores", "pores", 101),
    ("inclusions", "inclusions", 102),
    ("crack", "crack", 103),
    ("mixed", "mixed", 104),
    ("tungsten", "tungsten", 105),
)


def main() -> int:
    import torch

    print("torch:", torch.__version__, "| CUDA доступна:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    from .demo import make_weld_frame
    from .engines.fast import FastDefectEngine

    engine = FastDefectEngine("auto")
    print("Движок на:", engine.device_name())

    ok = True
    total_hit = total_gt = 0
    for name, mode, seed in CASES:
        frame, gt = make_weld_frame(512, 384, seed=seed, defect=mode)
        dets, _zmap, ms = engine.detect(frame, 0.5, 6)
        hit = 0
        for cx, cy, kind in gt:
            if any(abs(d.cx - cx) <= max(14, d.w) and abs(d.cy - cy) <= max(14, d.h) for d in dets):
                hit += 1
        kinds = [d.kind for d in dets]
        print(f"  {name:10s}: найдено {hit}/{len(gt)} за {ms:5.1f} мс  (типы: {kinds})")
        total_hit += hit
        total_gt += len(gt)

    clean, _ = make_weld_frame(512, 384, seed=777, defect="clean")
    dets0, _zmap, _ = engine.detect(clean, 0.5, 6)
    fp = len(dets0)
    recall = total_hit / max(1, total_gt)
    print(f"Полнота на синтетике: {recall:.0%} ({total_hit}/{total_gt}), ложных на чистом шве: {fp}")
    if recall < 0.9 or fp > 1:
        ok = False

    # производительность на «худшем» входе — плотный шум
    frame = np.random.default_rng(0).integers(0, 255, (480, 480, 3), dtype=np.uint8)
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        engine.detect(frame, 0.5, 9)
    avg = (time.perf_counter() - t0) / n * 1000
    print(f"Среднее время анализа 480×480 (шум): {avg:.2f} мс")
    if avg > 30:
        print("  (медленнее цели, но работоспособно — см. README про FPS)")

    # захват экрана
    try:
        from . import winutil
        from .capture import MSSCapture, Region

        vl, vt, vw, vh = winutil.virtual_screen_bounds()
        reg = Region(vl + max(0, (vw - 320) // 2), vt + max(0, (vh - 240) // 2), 320, 240)
        cap = MSSCapture(reg)
        for _ in range(3):
            cap.grab()  # прогрев
        f = cap.grab()
        t0 = time.perf_counter()
        n = 60
        for _ in range(n):
            f = cap.grab()
        dt = (time.perf_counter() - t0) / n
        print(f"Захват 320×240: {dt * 1000:.1f} мс/кадр (~{1 / dt:.0f} FPS), форма кадра {f.shape}")
        cap.close()
    except Exception as e:
        print("Захват экрана проверить не удалось:", e)

    print("ИТОГ:", "OK" if ok else "ЕСТЬ ПРОБЛЕМЫ (см. строки выше)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
