"""Обучение и дообучение YOLO-детектора дефектов сварного шва.

Данные:
  * синтетические снимки генерируются demo.make_weld_frame (с авторазметкой);
  * пользовательские — кладите в datasets/user/images/*.png|jpg и
    datasets/user/labels/*.txt (формат YOLO: class cx cy w h, нормированные 0..1;
    классы: 0 — пора, 1 — включение, 2 — трещина/непровар, 3 — вольфрам).

Запуск:
  python -m xray_loupe.train --epochs 30          # базовая модель + дообучение
  python -m xray_loupe.train --epochs 30 --user   # добавить пользовательские данные

Результат: models/weld_yolo.pt (лучшие веса).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

from .config import default_trained_weights, project_root
from .demo import make_weld_frame

CLASSES = ["pore", "inclusion", "crack", "tungsten"]
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}

ProgressCb = Callable[[int, int, str], None]

TRAIN_MODES = ("pores", "inclusions", "crack", "mixed", "tungsten", "clean")


# ------------------------------------------------------------------ датасет

def _dataset_root() -> str:
    return os.path.join(project_root(), "datasets", "weld")


def user_dir() -> str:
    return os.path.join(project_root(), "datasets", "user")


def _write_label(path: str, boxes: list, w: int, h: int) -> None:
    lines = []
    for x1, y1, x2, y2, kind in boxes:
        cid = CLASS_IDS.get(kind)
        if cid is None:
            continue
        bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 3:
            continue
        cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _augment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = rgb.astype(np.float32)
    img *= float(rng.uniform(0.75, 1.25))          # яркость
    mean = img.mean()
    img = (img - mean) * float(rng.uniform(0.8, 1.2)) + mean  # контраст
    if rng.random() < 0.2:                          # инверсия (негатив)
        img = 255.0 - img
    out = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.4, 1.1)))
    if rng.random() < 0.35:
        noise = rng.normal(0, float(rng.uniform(1.0, 4.0)), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def build_synthetic(out_root: str, n_train: int = 500, n_val: int = 100,
                    seed0: int = 10000,
                    progress: Optional[ProgressCb] = None) -> None:
    """Генерирует синтетический датасет (изображения + YOLO-разметка)."""
    rng = np.random.default_rng(seed0)
    for split, n in (("train", n_train), ("val", n_val)):
        img_dir = os.path.join(out_root, "images", split)
        lbl_dir = os.path.join(out_root, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for i in range(n):
            mode = str(rng.choice(TRAIN_MODES, p=[0.17, 0.12, 0.16, 0.28, 0.12, 0.15]))
            w = int(rng.integers(15, 24)) * 32
            h = int(rng.integers(12, 19)) * 32
            seed = int(seed0 + i + (0 if split == "train" else 900000))
            rgb, _gt, boxes = make_weld_frame(w, h, seed=seed, defect=mode, boxes=True)
            rgb = _augment(rgb, rng)
            name = f"{mode}_{seed}.png"
            Image.fromarray(rgb).save(os.path.join(img_dir, name))
            _write_label(os.path.join(lbl_dir, name[:-4] + ".txt"), boxes, w, h)
            if progress and i % 25 == 0:
                progress(i, n, f"Синтетика ({split}): {i}/{n}")


def copy_user_dataset(out_root: str, progress: Optional[ProgressCb] = None) -> int:
    """Копирует пользовательские размеченные снимки в train/val датасета."""
    src = user_dir()
    img_src, lbl_src = os.path.join(src, "images"), os.path.join(src, "labels")
    if not (os.path.isdir(img_src) and os.path.isdir(lbl_src)):
        return 0
    files = [f for f in os.listdir(img_src)
             if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    n = 0
    for i, f in enumerate(sorted(files)):
        stem = os.path.splitext(f)[0]
        lbl = os.path.join(lbl_src, stem + ".txt")
        if not os.path.isfile(lbl):
            continue
        split = "val" if i % 7 == 0 else "train"
        Image.open(os.path.join(img_src, f)).save(
            os.path.join(out_root, "images", split, f"user_{f}"))
        shutil.copy2(lbl, os.path.join(out_root, "labels", split, f"user_{stem}.txt"))
        n += 1
        if progress and i % 10 == 0:
            progress(i, len(files), f"Пользовательские данные: {i}/{len(files)}")
    return n


def prepare_dataset(include_user: bool = True, n_train: int = 500, n_val: int = 100,
                    progress: Optional[ProgressCb] = None) -> str:
    """Собирает датасет заново → путь к data.yaml."""
    root = _dataset_root()
    if os.path.isdir(root):
        shutil.rmtree(root)
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
    build_synthetic(root, n_train, n_val, progress=progress)
    n_user = copy_user_dataset(root, progress=progress) if include_user else 0
    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
            f"path: {root}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
        )
    print(f"[train] датасет готов: {root} (пользовательских: {n_user})")
    return yaml_path


# ------------------------------------------------------------------ обучение

def train_model(epochs: int = 30, imgsz: int = 640, batch: int = 16,
                include_user: bool = True, n_train: int = 500, n_val: int = 100,
                progress: Optional[ProgressCb] = None) -> str:
    """Обучает/дообучает YOLO и сохраняет веса → models/weld_yolo.pt."""
    import torch
    from ultralytics import YOLO

    data = prepare_dataset(include_user, n_train, n_val, progress=progress)
    weights = default_trained_weights()
    base = weights if os.path.isfile(weights) else "yolo11n.pt"
    if progress:
        progress(0, epochs, f"База: {os.path.basename(base)}")

    model = YOLO(base)

    def _cb(trainer):
        if progress:
            progress(int(trainer.epoch) + 1, epochs,
                     f"Эпоха {int(trainer.epoch) + 1}/{epochs}")

    try:
        model.add_callback("on_train_epoch_end", _cb)
    except Exception:
        pass

    device = 0 if torch.cuda.is_available() else "cpu"
    runs = os.path.join(project_root(), "runs")
    model.train(
        data=data, epochs=epochs, imgsz=imgsz, batch=batch, device=device,
        project=runs, name="weld", exist_ok=True, verbose=False, workers=0,
        plots=False, cache=False,
    )
    best = os.path.join(runs, "weld", "weights", "best.pt")
    if not os.path.isfile(best):
        raise RuntimeError("Обучение завершилось без best.pt")
    shutil.copy2(best, weights)
    if progress:
        progress(epochs, epochs, "Готово")
    return weights


# ------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Обучение YOLO-детектора дефектов XRayLoupe")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--train", type=int, default=500, help="число синтетических train-кадров")
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--no-user", action="store_true", help="не добавлять datasets/user")
    args = ap.parse_args(argv)

    def show(e, total, msg):
        print(f"[{e}/{total}] {msg}", flush=True)

    path = train_model(args.epochs, args.imgsz, args.batch,
                       include_user=not args.no_user,
                       n_train=args.train, n_val=args.val, progress=show)
    print("Веса сохранены:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
