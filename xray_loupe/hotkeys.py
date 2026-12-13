"""Глобальные горячие клавиши (библиотека keyboard).

Регистрируем только Ctrl+Alt+R («новая область») — остальные клавиши
намеренно привязаны к окну приложения (mainwindow), чтобы не перехватывать
пробел и Enter у остальных программ, пока лупа работает в фоне.
Если библиотека не встала — программа работает, но только через кнопку.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Signal


class HotkeyBridge(QObject):
    new_region = Signal()


_handles = []


def start_global_hotkeys() -> Optional[HotkeyBridge]:
    try:
        import keyboard
    except Exception as e:
        print("[hotkeys] библиотека keyboard недоступна:", e)
        return None

    bridge = HotkeyBridge()

    def _on_new_region() -> None:
        bridge.new_region.emit()  # queued-доставка в GUI-поток

    try:
        _handles.append(keyboard.add_hotkey("ctrl+alt+r", _on_new_region, suppress=False))
    except Exception as e:
        print("[hotkeys] не удалось зарегистрировать Ctrl+Alt+R:", e)
        return None
    return bridge


def stop_global_hotkeys(bridge: Optional[HotkeyBridge]) -> None:
    try:
        import keyboard
        for h in _handles:
            try:
                keyboard.remove_hotkey(h)
            except (KeyError, ValueError):
                pass
    except Exception:
        pass
    _handles.clear()
