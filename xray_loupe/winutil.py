"""Windows-специфика: DPI, исключение окон из захвата, клик-сквозь, мониторы.

Всё здесь работает в *физических* пикселях виртуального экрана — ровно так, как
экран видят mss и SetWindowDisplayAffinity. Преобразование в логические
пиксели Qt выполняется в overlay.py через devicePixelRatio.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Tuple

_user32 = ctypes.windll.user32

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WDA_NONE = 0x0
WDA_MONITOR = 0x1
WDA_EXCLUDEFROMCAPTURE = 0x11  # Win10 2004+: окно исчезает из захвата целиком

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


def make_dpi_aware() -> None:
    """Per-Monitor v2 (Win10 1703+), иначе классический SetProcessDPIAware."""
    try:
        if _user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return
    except AttributeError:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        _user32.SetProcessDPIAware()


def _get_exstyle(hwnd: int) -> int:
    if hasattr(_user32, "GetWindowLongPtrW"):
        return _user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    return _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)


def _set_exstyle(hwnd: int, style: int) -> None:
    if hasattr(_user32, "SetWindowLongPtrW"):
        _user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)
    else:
        _user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)


def exclude_from_capture(hwnd: int) -> bool:
    """Окно не попадает в захват экрана (лупа не «съедает» сама себя)."""
    for affinity in (WDA_EXCLUDEFROMCAPTURE, WDA_MONITOR):
        if _user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), wintypes.UINT(affinity)):
            return True
    return False


def make_click_through(hwnd: int) -> None:
    """Клики проходят сквозь окно (рамка не мешает работать с просмотрщиком под ней)."""
    style = _get_exstyle(hwnd)
    _set_exstyle(hwnd, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)


def get_cursor_pos() -> Tuple[int, int]:
    pt = wintypes.POINT()
    _user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


@dataclass
class MonitorInfo:
    left: int
    top: int
    width: int
    height: int
    primary: bool
    device: str


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


def monitors() -> List[MonitorInfo]:
    """Список мониторов в физических пикселях (процесс должен быть DPI-aware)."""
    result: List[MonitorInfo] = []
    MONITORINFOF_PRIMARY = 1
    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM,
    )

    def cb(hmon, hdc, lprect, lparam):
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            result.append(MonitorInfo(
                r.left, r.top, r.right - r.left, r.bottom - r.top,
                bool(mi.dwFlags & MONITORINFOF_PRIMARY), str(mi.szDevice),
            ))
        return True

    _user32.EnumDisplayMonitors(None, None, MonitorEnumProc(cb), 0)
    return result


def virtual_screen_bounds() -> Tuple[int, int, int, int]:
    """(left, top, width, height) всего виртуального экрана, физ. пиксели."""
    ms = monitors()
    if not ms:
        return (
            _user32.GetSystemMetrics(SM_XVIRTUALSCREEN),
            _user32.GetSystemMetrics(SM_YVIRTUALSCREEN),
            _user32.GetSystemMetrics(SM_CXVIRTUALSCREEN),
            _user32.GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    l = min(m.left for m in ms)
    t = min(m.top for m in ms)
    r = max(m.left + m.width for m in ms)
    b = max(m.top + m.height for m in ms)
    return l, t, r - l, b - t


def clamp_region(region: dict, min_size: int = 64) -> dict:
    """Обрезает регион по виртуальному экрану и ограничивает минимальный размер."""
    vl, vt, vw, vh = virtual_screen_bounds()
    l = max(vl, int(region["left"]))
    t = max(vt, int(region["top"]))
    w = max(min_size, min(int(region["width"]), vw))
    h = max(min_size, min(int(region["height"]), vh))
    if l + w > vl + vw:
        l = vl + vw - w
    if t + h > vt + vh:
        t = vt + vh - h
    return {"left": l, "top": t, "width": w, "height": h}
