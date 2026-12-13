"""Локальный нейро-«консультант» на Qwen3-VL: второе мнение с рамками и пояснением.

Загружается лениво при первом запросе (веса ~4.4 ГБ скачиваются с Hugging Face
один раз и кэшируются). Работает в отдельном потоке, GUI не блокирует.
Модель умеет выдавать рамки объектов в JSON с координатами в шкале 0–1000 —
это и есть grounding, на котором построен разбор ответа.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, Signal

DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

# Корень проекта (папка над xray_loupe/): здесь могут лежать models/ и .hf-model/.
_BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_BASE)
# Локальная папка модели рядом с кодом (models/<модель>/): если существует,
# консультант грузится из неё напрямую и работает без интернета.
def _local_model_dir() -> Optional[str]:
    name = DEFAULT_MODEL.split("/")[-1]
    for root, tag in ((PROJECT_ROOT, "models"), (PROJECT_ROOT, "models"), (_BASE, "models")):
        p = os.path.join(root, tag, name)
        if os.path.isfile(os.path.join(p, "model.safetensors")):
            return p
    return None


def _model_source() -> Tuple[str, dict]:
    """→ (источник модели, kwargs для from_pretrained). Приоритет у локальной папки."""
    local = _local_model_dir()
    if local:
        return local, {"local_files_only": True}
    return DEFAULT_MODEL, {}

PROMPT = (
    "Ты — ассистент дефектоскописта. Перед тобой увеличенный участок "
    "рентгеновского снимка сварного соединения (копия с экрана компьютера, 8 бит). "
    "Внимательно осмотри изображение и найди вероятные дефекты: поры, шлаковые "
    "включения, вольфрамовые включения, непровары, трещины, подрезы. Не путай "
    "с дефектами усиление валика, линию сплавления и рёбра шва. "
    "Ответ верни ТОЛЬКО JSON без markdown: "
    '{"defects": [{"bbox_2d": [x_min, y_min, x_max, y_max], '
    '"label": "пора|шлаковое включение|вольфрамовое включение|непровар|трещина|'
    'подрез|другое", "confidence": 0.0}], '
    '"summary": "краткое пояснение по-русски: что видно на участке, опасны ли '
    'найденные дефекты, что стоит проверить"}. '
    "Координаты bbox_2d заданы в шкале 0–1000 относительно размеров изображения. "
    "Если дефектов не видно — верни пустой список defects и опиши в summary, "
    "что участок выглядит однородным."
)


@dataclass
class ConsultantDefect:
    x: int
    y: int
    w: int
    h: int
    label: str = "дефект"
    confidence: float = 0.0


@dataclass
class ConsultantResult:
    defects: List[ConsultantDefect] = field(default_factory=list)
    summary: str = ""
    raw: str = ""
    elapsed_ms: int = 0
    model: str = ""


def parse_consultant_json(text: str, frame_w: int, frame_h: int) -> Tuple[List[ConsultantDefect], str]:
    """Толерантный разбор ответа модели: мусор → ([], ''), без исключений.

    Принимает: координаты в шкале 0–1000 (стандарт grounding у Qwen-VL и Gemma),
    доли 0..1; рамки с перепутанными углами; ```-ограждения; текст вокруг JSON;
    confidence в процентах. Координаты-«пиксели» намеренно не поддерживаем:
    модель инструктирована на шкалу 0–1000, и двусмысленная эвристика только
    вносит ошибки.
    """
    if not text:
        return [], ""
    txt = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    obj: Optional[dict] = None
    for i, ch in enumerate(txt):
        if ch == "{":
            try:
                candidate, _ = dec.raw_decode(txt[i:])
                if isinstance(candidate, dict):
                    obj = candidate
                    break
            except ValueError:
                continue
    if obj is None:
        return [], ""

    defects: List[ConsultantDefect] = []
    raw_items = obj.get("defects")
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if isinstance(raw_items, list):
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            box = it.get("bbox_2d") or it.get("box_2d") or it.get("bbox")
            if not (isinstance(box, (list, tuple)) and len(box) >= 4):
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box[:4])
            except (TypeError, ValueError):
                continue
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:  # доли 0..1
                sx, sy = float(frame_w), float(frame_h)
            else:                                               # шкала 0–1000
                sx, sy = frame_w / 1000.0, frame_h / 1000.0
            x1, x2 = sorted((x1 * sx, x2 * sx))
            y1, y2 = sorted((y1 * sy, y2 * sy))
            x1 = int(max(0, min(frame_w - 1, x1)))
            x2 = int(max(1, min(frame_w, x2)))
            y1 = int(max(0, min(frame_h - 1, y1)))
            y2 = int(max(1, min(frame_h, y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            label = str(it.get("label") or "дефект").strip() or "дефект"
            try:
                conf = float(it.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            if conf > 1.0:  # модель дала проценты
                conf /= 100.0
            conf = max(0.0, min(1.0, conf))
            defects.append(ConsultantDefect(x1, y1, x2 - x1, y2 - y1, label, conf))

    summary = str(obj.get("summary") or "").strip()
    return defects, summary


class Consultant(QObject):
    """Обёртка над Qwen3-VL. Метод analyze() вызывается из рабочего потока."""

    loading = Signal(str)    # статус загрузки/работы (для панели)
    done = Signal(object)    # ConsultantResult
    failed = Signal(str)

    def __init__(self, model_id: str = DEFAULT_MODEL, use_4bit: bool = False):
        super().__init__()
        self.model_id = model_id
        self.use_4bit = use_4bit
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ состояние

    def is_cached(self) -> bool:
        """Веса уже скачаны? Приоритет — локальная папка models/<модель>/."""
        # Локальная папка модели рядом с кодом (переносимый, офлайн-источник).
        if _local_model_dir():
            return True
        # Запасной путь: системный кэш Hugging Face.
        sys_home = os.environ.get("HF_HOME",
                                  os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
        cache_dir = sys_home if os.path.basename(sys_home.rstrip("\\/")) == "huggingface" \
            else os.path.join(sys_home, "hub")
        if os.path.isdir(cache_dir):
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(self.model_id, local_files_only=True,
                                  cache_dir=cache_dir, force_download=False)
                return True
            except Exception:
                pass
        return False

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # ------------------------------------------------------------ загрузка

    def _load(self) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        except ImportError:
            try:
                from transformers import AutoModelForImageTextToText as ModelCls
            except ImportError:  # совсем старые версии transformers
                from transformers import AutoModelForVision2Seq as ModelCls

        source_id, source_kw = _model_source()
        if source_id == DEFAULT_MODEL:
            self.loading.emit(f"Проверка/загрузка весов {self.model_id} (первый раз — до ~4.4 ГБ)…")
        else:
            self.loading.emit(f"Загрузка модели из локальной папки {source_id}…")

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        extra = dict(source_kw)
        if self.use_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                extra["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                self.loading.emit("bitsandbytes недоступна — загружаю в bf16.")

        self.loading.emit("Загрузка модели в видеопамять…")
        try:
            try:
                model = ModelCls.from_pretrained(source_id, device_map="auto", dtype=dtype, **extra)
            except TypeError:
                model = ModelCls.from_pretrained(source_id, device_map="auto", torch_dtype=dtype, **extra)
        except torch.cuda.OutOfMemoryError:
            self.loading.emit("Не хватило видеопамяти — переключаюсь на CPU (медленно).")
            model = ModelCls.from_pretrained(source_id, device_map="cpu", **extra)
        model.eval()

        self.loading.emit("Загрузка процессора…")
        processor = AutoProcessor.from_pretrained(source_id, **source_kw)

        self._model = model
        self._processor = processor

    # ------------------------------------------------------------ анализ

    def analyze(self, frame_rgb: np.ndarray) -> ConsultantResult:
        """Блокирующий вызов: строка ответа модели → рамки + пояснение."""
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        if self._model is None or self._processor is None:
            with self._lock:
                if self._model is None or self._processor is None:
                    try:
                        self._load()
                    except Exception as e:
                        self.failed.emit(f"Не удалось загрузить модель: {type(e).__name__}: {e}")
                        raise
        assert self._model is not None and self._processor is not None

        self.loading.emit("Консультант смотрит на снимок…")
        h, w = frame_rgb.shape[:2]
        pil = Image.fromarray(frame_rgb)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil},
            {"type": "text", "text": PROMPT},
        ]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[pil], return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=600, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        raw = self._processor.batch_decode(out, skip_special_tokens=True)[0].strip()
        defects, summary = parse_consultant_json(raw, w, h)
        return ConsultantResult(defects, summary, raw, int((time.perf_counter() - t0) * 1000), self.model_id)
