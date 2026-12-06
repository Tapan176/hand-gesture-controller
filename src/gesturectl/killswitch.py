"""Global kill-switch hotkey (works while another window has focus)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gesturectl.config import parse_hotkey
from gesturectl.keys import MODIFIERS

_PYNPUT_SPECIAL = {"win": "<cmd>", "esc": "<esc>", "tab": "<tab>", "space": "<space>"}


def to_pynput_hotkey(spec: str) -> str:
    """``ctrl+alt+q`` -> ``<ctrl>+<alt>+q`` (pynput GlobalHotKeys syntax)."""
    out: list[str] = []
    for part in parse_hotkey(spec):
        if part in MODIFIERS:
            out.append(_PYNPUT_SPECIAL.get(part, f"<{part}>"))
        elif part in _PYNPUT_SPECIAL:
            out.append(_PYNPUT_SPECIAL[part])
        elif len(part) == 1:
            out.append(part)
        else:
            out.append(f"<{part}>")  # f1..f24, arrows, ...
    return "+".join(out)


class KillSwitch:
    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        self._combo = to_pynput_hotkey(hotkey)
        self._callback = callback
        self._listener: Any = None

    def start(self) -> None:
        from pynput import keyboard  # lazy: needs a desktop session

        self._listener = keyboard.GlobalHotKeys({self._combo: self._callback})
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
