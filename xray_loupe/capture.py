"""Захват области экрана.

Базовый бэкенд — mss (BitBlt/DC внутри, стабилен на Win11, корректно берёт
отрицательные координаты второго монитора). В планах быстрый бэкенд на
Windows Graphics Capture / DXGI — поэтому здесь протокол BaseCapture: любой
новый бэкенд достаточно реализовать методом grab() -> RGB uint8 (H, W, 3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

try:
    import mss
except ImportError as e:  # pragma: no cover
    raise ImportError("Не установлен пакет mss: pip install mss") from e


@dataclass
class Region:
    """Прямоугольная область экрана в физических пикселях виртуального экрана."""

    left: int
    top: int
    width: int
    height: int

    @classmethod
    def from_dict(cls, d: dict) -> "Region":
        return cls(int(d["left"]), int(d["top"]), int(d["width"]), int(d["height"]))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


class BaseCapture:
    """Протокол бэкенда захвата."""

    def grab(self) -> np.ndarray:  # pragma: no cover — интерфейс
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover — интерфейс
        pass


class MSSCapture(BaseCapture):
    """Захват через mss. Экземпляр должен жить в одном потоке (mss не потокобезопасен)."""

    def __init__(self, region: Region):
        self.region = region
        self._sct: Optional["mss.base.MSSBase"] = None

    def _ensure(self) -> None:
        if self._sct is None:
            self._sct = mss.mss()

    def grab(self) -> np.ndarray:
        self._ensure()
        r = self.region
        raw = self._sct.grab({
            "left": r.left, "top": r.top, "width": r.width, "height": r.height,
        })
        bgra = np.asarray(raw)                          # (H, W, 4) BGRA
        return np.ascontiguousarray(bgra[:, :, 2::-1])  # → RGB (H, W, 3)

    def close(self) -> None:
        self._sct = None
