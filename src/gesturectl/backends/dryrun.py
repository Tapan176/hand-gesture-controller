"""Backend that only logs. Used for dry-run mode and in tests."""

from __future__ import annotations

import logging

from gesturectl.backends.base import InputBackend

log = logging.getLogger("gesturectl.dryrun")


class DryRunBackend(InputBackend):
    """Records every call and tracks held keys / buttons so tests can assert nothing sticks."""

    def __init__(self, screen: tuple[int, int] = (1920, 1080), quiet: bool = False) -> None:
        self._screen = screen
        self._quiet = quiet
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.held_keys: set[str] = set()
        self.held_buttons: set[str] = set()

    def _rec(self, name: str, *args: object) -> None:
        self.calls.append((name, args))
        if not self._quiet:
            log.info("DRY-RUN %s%s", name, args if args else "")

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]

    def screen_size(self) -> tuple[int, int]:
        return self._screen

    def move_pointer(self, x: int, y: int) -> None:
        self._rec("move_pointer", x, y)

    def button_down(self, button: str) -> None:
        self.held_buttons.add(button)
        self._rec("button_down", button)

    def button_up(self, button: str) -> None:
        self.held_buttons.discard(button)
        self._rec("button_up", button)

    def click(self, button: str) -> None:
        self._rec("click", button)

    def scroll(self, dx: int, dy: int) -> None:
        self._rec("scroll", dx, dy)

    def key_down(self, key: str) -> None:
        self.held_keys.add(key)
        self._rec("key_down", key)

    def key_up(self, key: str) -> None:
        self.held_keys.discard(key)
        self._rec("key_up", key)

    def tap(self, x: int, y: int) -> None:
        self._rec("tap", x, y)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        self._rec("swipe", x1, y1, x2, y2, duration_ms)

    def nav(self, name: str) -> None:
        self._rec("nav", name)

    def release_all(self) -> None:
        for key in sorted(self.held_keys):
            self._rec("key_up", key)
        for button in sorted(self.held_buttons):
            self._rec("button_up", button)
        self.held_keys.clear()
        self.held_buttons.clear()

    def close(self) -> None:
        self.release_all()
