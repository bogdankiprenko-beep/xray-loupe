"""Region: сериализация; clamp_region: обрезка по виртуальному экрану."""

import pytest

from xray_loupe.capture import Region
from xray_loupe.winutil import clamp_region, virtual_screen_bounds


def test_region_roundtrip():
    r = Region(5, 6, 100, 50)
    r2 = Region.from_dict(r.to_dict())
    assert r2 == r
    assert r.right == 105 and r.bottom == 56


@pytest.mark.skipif(virtual_screen_bounds() == (0, 0, 0, 0), reason="нет виртуального экрана")
def test_clamp_keeps_inside():
    vl, vt, vw, vh = virtual_screen_bounds()
    # регион, вылезающий за все границы
    clamped = clamp_region({"left": vl + vw - 10, "top": vt + vh - 10, "width": 500, "height": 500})
    assert clamped["left"] >= vl
    assert clamped["top"] >= vt
    assert clamped["left"] + clamped["width"] <= vl + vw
    assert clamped["top"] + clamped["height"] <= vt + vh


def test_clamp_min_size():
    clamped = clamp_region({"left": 100, "top": 100, "width": 10, "height": 5})
    assert clamped["width"] >= 64
    assert clamped["height"] >= 64


def test_clamp_tiny_screen_bounds_fallback():
    # виртуальный экран 800×600 «на бумаге»: min_size не должен превышать его
    clamped = clamp_region({"left": 0, "top": 0, "width": 3000, "height": 3000}, min_size=64)
    vl, vt, vw, vh = virtual_screen_bounds()
    assert clamped["width"] <= vw
    assert clamped["height"] <= vh
