"""Сохранение и загрузка настроек."""

import xray_loupe.config as config
from xray_loupe.config import Settings


def test_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir_override", str(tmp_path))
    s = Settings()
    s.region = {"left": 10, "top": 20, "width": 300, "height": 200}
    s.sensitivity = 0.73
    s.zoom = 3.5
    s.save()

    loaded = Settings.load()
    assert loaded.region == {"left": 10, "top": 20, "width": 300, "height": 200}
    assert abs(loaded.sensitivity - 0.73) < 1e-9
    assert abs(loaded.zoom - 3.5) < 1e-9


def test_missing_file_returns_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir_override", str(tmp_path / "nope"))
    s = Settings.load()
    assert s.sensitivity == Settings().sensitivity
    assert s.region is None


def test_corrupt_file_returns_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir_override", str(tmp_path))
    with open(config.Settings.path(), "w", encoding="utf-8") as f:
        f.write("{не json")
    s = Settings.load()
    assert s.sensitivity == Settings().sensitivity
