"""The `InputBackend` interface: the only place that talks to an OS or a device.

Backends take concrete pixel coordinates and key names. They never decide *when* to do
something; that is the recognizer's and the executor's job.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class UnsupportedAction(Exception):
    """The backend cannot perform this action (e.g. a hotkey on Android)."""


class FailSafeTriggered(Exception):
    """The OS-level fail-safe fired (pyautogui: physical mouse sent to a screen corner)."""


class InputBackend(ABC):
    @abstractmethod
    def screen_size(self) -> tuple[int, int]: ...

    @abstractmethod
    def release_all(self) -> None:
        """Release every key and mouse button this backend may be holding. Must be idempotent."""

    @abstractmethod
    def close(self) -> None: ...

    def move_pointer(self, x: int, y: int) -> None:
        raise UnsupportedAction("move_pointer")

    def button_down(self, button: str) -> None:
        raise UnsupportedAction("button_down")

    def button_up(self, button: str) -> None:
        raise UnsupportedAction("button_up")

    def click(self, button: str) -> None:
        raise UnsupportedAction("click")

    def scroll(self, dx: int, dy: int) -> None:
        raise UnsupportedAction("scroll")

    def key_down(self, key: str) -> None:
        raise UnsupportedAction("key_down")

    def key_up(self, key: str) -> None:
        raise UnsupportedAction("key_up")

    def tap(self, x: int, y: int) -> None:
        raise UnsupportedAction("tap")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        raise UnsupportedAction("swipe")

    def nav(self, name: str) -> None:
        raise UnsupportedAction("nav")
