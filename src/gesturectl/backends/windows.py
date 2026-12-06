"""Windows input backend (pyautogui). No gesture logic here.

Known limits (see README): synthetic input cannot control elevated (administrator) windows
or the secure desktop, and only the primary monitor is addressed.
"""

from __future__ import annotations

import atexit
import logging
import sys
from typing import Any

from gesturectl.backends.base import FailSafeTriggered, InputBackend

log = logging.getLogger(__name__)

# canonical key name -> pyautogui key name (everything else is passed through)
_KEYMAP = {
    "win": "winleft",
    "esc": "esc",
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "volume_mute": "volumemute",
    "media_play_pause": "playpause",
    "plus": "+",
    "minus": "-",
}


def _enable_dpi_awareness() -> None:
    """Without this, 125%/150% display scaling makes pointer coordinates wrong."""
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined, unused-ignore]
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined, unused-ignore]
    except Exception:
        log.warning("could not enable DPI awareness; pointer position may be off")


class WindowsBackend(InputBackend):
    def __init__(self, pg: Any = None) -> None:
        if pg is None:
            if sys.platform == "win32":
                _enable_dpi_awareness()
            import pyautogui  # lazy: needs a display, and is an optional extra

            pg = pyautogui

            atexit.register(self.release_all)
        pg.FAILSAFE = True  # physical mouse to a screen corner aborts
        pg.PAUSE = 0  # the default 0.1 s pause per call would wreck latency
        pg.MINIMUM_DURATION = 0
        self._pg = pg
        self._held_keys: list[str] = []
        self._held_buttons: list[str] = []

    def _call(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, _pause=False, **kwargs)
        except self._pg.FailSafeException as exc:
            raise FailSafeTriggered(str(exc)) from exc

    def screen_size(self) -> tuple[int, int]:
        w, h = self._pg.size()
        return int(w), int(h)

    def move_pointer(self, x: int, y: int) -> None:
        self._call(self._pg.moveTo, x, y)

    def button_down(self, button: str) -> None:
        self._call(self._pg.mouseDown, button=button)
        if button not in self._held_buttons:
            self._held_buttons.append(button)

    def button_up(self, button: str) -> None:
        try:
            self._call(self._pg.mouseUp, button=button)
        finally:
            if button in self._held_buttons:
                self._held_buttons.remove(button)

    def click(self, button: str) -> None:
        self._call(self._pg.click, button=button)

    def scroll(self, dx: int, dy: int) -> None:
        if dy:
            self._call(self._pg.scroll, dy)
        if dx:
            self._call(self._pg.hscroll, dx)

    def key_down(self, key: str) -> None:
        mapped = _KEYMAP.get(key, key)
        self._call(self._pg.keyDown, mapped)
        if key not in self._held_keys:
            self._held_keys.append(key)

    def key_up(self, key: str) -> None:
        try:
            self._call(self._pg.keyUp, _KEYMAP.get(key, key))
        finally:
            if key in self._held_keys:
                self._held_keys.remove(key)

    def release_all(self) -> None:
        """Release everything held. Bypasses the fail-safe: a user who flung the mouse into a
        corner to abort must not be left with a stuck Alt key or mouse button."""
        previous = self._pg.FAILSAFE
        self._pg.FAILSAFE = False
        try:
            for key in reversed(self._held_keys):
                self._best_effort(self._pg.keyUp, _KEYMAP.get(key, key))
            for button in self._held_buttons:
                self._best_effort(self._pg.mouseUp, button=button)
            self._held_keys.clear()
            self._held_buttons.clear()
        finally:
            self._pg.FAILSAFE = previous

    def _best_effort(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, _pause=False, **kwargs)
        except Exception:
            log.exception("failed to release input; continuing with the rest")

    def close(self) -> None:
        self.release_all()
