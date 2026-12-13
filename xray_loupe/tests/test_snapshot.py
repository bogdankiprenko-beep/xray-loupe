"""Сохранение снимка: файлы создаются, JSON корректный."""

import json
import os

import numpy as np

from xray_loupe.engines.fast import Detection
from xray_loupe.snapshot import save_snapshot


def _frame() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)


def test_save_snapshot(tmp_path):
    frame = _frame()
    dets = [
        Detection(10, 12, 8, 9, 0.7, "pore"),
        Detection(50, 60, 20, 4, 0.4, "crack"),
    ]
    paths = save_snapshot(str(tmp_path), frame, dets, {"left": 0, "top": 0, "width": 160, "height": 120},
                          consultant_summary="проверка")
    for key in ("raw", "annotated", "json"):
        assert os.path.isfile(paths[key]), key

    with open(paths["json"], encoding="utf-8") as f:
        report = json.load(f)
    assert report["consultant_summary"] == "проверка"
    assert report["region"]["width"] == 160
    assert len(report["detections"]) == 2
    assert report["detections"][0]["kind"] == "pore"
    assert report["detections"][0]["x"] == 10
