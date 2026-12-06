"""Motion primitives: discrete swipes and continuous axis stepping."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Collection

from gesturectl.config import SwipeCfg

_OPPOSITE = {"left": "right", "right": "left", "up": "down", "down": "up"}
_MIN_SAMPLE_SPAN_S = 0.06


class SwipeDetector:
    """Detects a fast, mostly-straight palm movement.

    Real hands swing back after a swipe; that return stroke would fire the opposite swipe.
    Two guards prevent it: a minimum speed (slow returns are ignored) and a longer cooldown
    for the opposite direction.
    """

    def __init__(self, cfg: SwipeCfg) -> None:
        self._cfg = cfg
        self._hist: deque[tuple[float, float, float]] = deque()
        self._last: tuple[float, str] | None = None

    def reset(self) -> None:
        self._hist.clear()
        self._last = None

    def cooling(self, t: float) -> bool:
        return self._last is not None and t - self._last[0] < self._cfg.cooldown_s

    def update(self, x: float, y: float, t: float, allowed: Collection[str]) -> str | None:
        cfg = self._cfg
        if self.cooling(t):
            self._hist.clear()
            return None
        self._hist.append((t, x, y))
        while self._hist and t - self._hist[0][0] > cfg.window_s:
            self._hist.popleft()
        for t0, x0, y0 in self._hist:
            dt = t - t0
            if dt < _MIN_SAMPLE_SPAN_S:
                break
            dx, dy = x - x0, y - y0
            if abs(dx) >= cfg.min_disp and abs(dx) >= cfg.dominance * abs(dy):
                direction = "right" if dx > 0 else "left"
            elif abs(dy) >= cfg.min_disp and abs(dy) >= cfg.dominance * abs(dx):
                direction = "down" if dy > 0 else "up"
            else:
                continue
            if direction not in allowed or math.hypot(dx, dy) / dt < cfg.min_speed:
                continue
            if (
                self._last is not None
                and _OPPOSITE[direction] == self._last[1]
                and t - self._last[0] < cfg.opposite_cooldown_s
            ):
                continue
            self._last = (t, direction)
            self._hist.clear()
            return direction
        return None


class AxisStepper:
    """Turns vertical hand movement into integer steps (+1 per `step` the hand moves up).

    The anchor follows the hand by whole steps only, so a still hand emits nothing and the
    leftover fraction is never lost.
    """

    def __init__(self, step: float) -> None:
        self._step = step
        self._anchor: float | None = None

    def reset(self) -> None:
        self._anchor = None

    def rebase(self, y: float) -> None:
        self._anchor = y

    def update(self, y: float) -> int:
        if self._anchor is None:
            self._anchor = y
            return 0
        steps = int((self._anchor - y) / self._step)  # truncates toward zero
        if steps:
            self._anchor -= steps * self._step
        return steps
