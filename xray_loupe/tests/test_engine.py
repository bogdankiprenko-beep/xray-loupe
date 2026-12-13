"""Качество и скорость быстрого движка на синтетических снимках."""

import time

import pytest

from xray_loupe.demo import make_weld_frame
from xray_loupe.engines.fast import FastDefectEngine

CASES = (
    ("pores", 101),
    ("inclusions", 102),
    ("crack", 103),
    ("mixed", 104),
    ("tungsten", 105),
)


@pytest.fixture(scope="module")
def engine():
    return FastDefectEngine("auto")


@pytest.mark.parametrize("mode,seed", CASES)
def test_finds_synthetic_defects(engine, mode, seed):
    frame, gt = make_weld_frame(512, 384, seed=seed, defect=mode)
    dets, zmap, ms = engine.detect(frame, 0.5, 6)
    assert zmap.shape[0] == frame.shape[0] and zmap.shape[1] == frame.shape[1]
    assert 0 < ms < 2000
    hit = 0
    for cx, cy, kind in gt:
        if any(abs(d.cx - cx) <= max(14, d.w) and abs(d.cy - cy) <= max(14, d.h) for d in dets):
            hit += 1
    assert hit == len(gt), (
        f"{mode}: найдено {hit}/{len(gt)}; движок вернул "
        f"{[(d.kind, round(d.score, 2)) for d in dets]}"
    )


def test_clean_frame_low_false_positives(engine):
    frame, gt = make_weld_frame(512, 384, seed=777, defect="clean")
    assert not gt
    dets, _, _ = engine.detect(frame, 0.5, 6)
    assert len(dets) <= 1, f"ложных срабатываний: {[(d.kind, d.score) for d in dets]}"


def test_speed_480(engine):
    import numpy as np
    frame = np.full((480, 480, 3), 120, np.uint8)
    t0 = time.perf_counter()
    for _ in range(50):
        engine.detect(frame, 0.5, 9)
    avg = (time.perf_counter() - t0) / 50 * 1000
    assert avg < 60, f"слишком медленно: {avg:.1f} мс/кадр"
