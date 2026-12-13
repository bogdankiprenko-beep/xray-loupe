"""Настройки приложения: хранятся в %LOCALAPPDATA%\\XRayLoupe\\settings.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

APP_NAME = "XRayLoupe"

_data_dir_override: Optional[str] = None  # подменяется в тестах


def project_root() -> str:
    """Корень проекта (папка, содержащая пакет xray_loupe)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def models_dir() -> str:
    d = os.path.join(project_root(), "models")
    os.makedirs(d, exist_ok=True)
    return d


def default_trained_weights() -> str:
    """Веса обученного YOLO-детектора дефектов."""
    return os.path.join(models_dir(), "weld_yolo.pt")


def datasets_dir() -> str:
    d = os.path.join(project_root(), "datasets")
    os.makedirs(d, exist_ok=True)
    return d


def app_data_dir() -> str:
    if _data_dir_override:
        d = _data_dir_override
    else:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        d = os.path.join(base, APP_NAME)
    os.makedirs(d, exist_ok=True)
    return d


def snapshots_dir() -> str:
    """Папка сохранённых снимков: Изображения\\XRayLoupe."""
    base = os.path.join(os.path.expanduser("~"), "Pictures")
    if not os.path.isdir(base):  # нестандартный профиль — кладём в данные приложения
        base = app_data_dir()
    d = os.path.join(base, APP_NAME)
    os.makedirs(d, exist_ok=True)
    return d


@dataclass
class Settings:
    region: Optional[dict] = None       # {"left","top","width","height"} — физ. пиксели виртуального экрана
    zoom: float = 2.0                   # множитель поверх «вписать в окно» (1..8)
    sensitivity: float = 0.5            # 0..1 — выше = больше находок и больше шума
    min_defect_px: int = 9              # минимальная площадь дефекта, пиксели кадра
    fps_cap: int = 30
    show_heatmap: bool = False
    consultant_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    consultant_4bit: bool = False
    device: str = "auto"                # auto | cuda | cpu
    detector: str = "fast"              # fast | trained
    trained_weights: str = ""           # пусто → models/weld_yolo.pt
    panel_width: int = 360
    window_size: Optional[list] = None  # [w, h] в логических пикселях

    _FILENAME = "settings.json"

    @classmethod
    def path(cls) -> str:
        return os.path.join(app_data_dir(), cls._FILENAME)

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            with open(cls.path(), "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(s, k) and not k.startswith("_"):
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass  # первый запуск или повреждённый файл — значения по умолчанию
        return s

    def save(self) -> None:
        try:
            with open(self.path(), "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        except OSError as e:
            print("[config] не удалось сохранить настройки:", e)
