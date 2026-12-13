"""Сохранение стоп-кадра: исходный PNG + аннотированный PNG + JSON-отчёт.

cv2.imwrite не пишет в пути с кириллицей (C:\\Users\\Богдан\\…), поэтому
используем связку imencode → tofile.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

_COLORS_BGR = {
    "pore": (48, 59, 255),
    "inclusion": (0, 149, 255),
    "crack": (136, 45, 255),
    "tungsten": (48, 230, 255),
}


def _imwrite_unicode(path: str, img_bgr: np.ndarray) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img_bgr)
    if ok:
        buf.tofile(path)
    return ok


def draw_annotations(frame_rgb: np.ndarray, dets) -> np.ndarray:
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    for i, d in enumerate(dets, 1):
        source = getattr(d, "source", "fast")
        color = (255, 255, 0) if source == "consultant" else _COLORS_BGR.get(d.kind, (255, 255, 255))
        label = getattr(d, "label", getattr(d, "kind", "дефект"))
        x2, y2 = d.x + d.w, d.y + d.h
        cv2.rectangle(bgr, (d.x, d.y), (x2, y2), color, 2)
        score = getattr(d, "score", getattr(d, "confidence", 0.0))
        text = f"{i}. {label} {round(score * 100)}%"
        y_text = max(14, d.y - 5)
        cv2.putText(bgr, text, (d.x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return bgr


def save_snapshot(
    directory: str,
    frame_rgb: np.ndarray,
    dets,
    region: dict,
    consultant_summary: Optional[str] = None,
) -> dict:
    os.makedirs(directory, exist_ok=True)
    base = os.path.join(directory, f"xray_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    raw_path, ann_path, json_path = base + ".png", base + "_annotated.png", base + ".json"
    _imwrite_unicode(raw_path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    _imwrite_unicode(ann_path, draw_annotations(frame_rgb, dets))

    report = {
        "app": "XRayLoupe",
        "created": datetime.now().isoformat(timespec="seconds"),
        "region": region,
        "detections": [
            {
                "kind": getattr(d, "kind", "consultant"),
                "label": getattr(d, "label", getattr(d, "kind", "дефект")),
                "x": d.x, "y": d.y, "w": d.w, "h": d.h,
                "score": getattr(d, "score", getattr(d, "confidence", 0.0)),
                "source": getattr(d, "source", "fast"),
            }
            for d in dets
        ],
        "consultant_summary": consultant_summary,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return {"raw": raw_path, "annotated": ann_path, "json": json_path}
