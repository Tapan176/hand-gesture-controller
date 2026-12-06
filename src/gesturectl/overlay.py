"""On-screen preview: landmarks, mode banner, FPS and per-stage latency."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gesturectl.events import GestureEvent
from gesturectl.landmarks import Hand

_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]  # fmt: skip


@dataclass
class Stats:
    """FPS over a sliding window of frame times, plus smoothed stage timings (milliseconds).

    FPS is frames / elapsed, not an average of 1/interval: the latter is biased upward
    whenever frame timing is jittery.
    """

    fps: float = 0.0
    track_ms: float = 0.0
    logic_ms: float = 0.0
    total_ms: float = 0.0
    window_s: float = 1.0
    _times: deque[float] = field(default_factory=deque)

    def update(self, track_ms: float, logic_ms: float, now: float, alpha: float = 0.1) -> None:
        self._times.append(now)
        while len(self._times) > 2 and now - self._times[0] > self.window_s:
            self._times.popleft()
        span = self._times[-1] - self._times[0]
        if len(self._times) > 1 and span > 0:
            self.fps = (len(self._times) - 1) / span
        total = track_ms + logic_ms
        for name, value in (("track_ms", track_ms), ("logic_ms", logic_ms), ("total_ms", total)):
            cur = getattr(self, name)
            setattr(self, name, value if cur == 0 else cur + alpha * (value - cur))


@dataclass
class OverlayState:
    live: bool
    engaged: bool = False
    killed: bool = False
    pose: str = "none"
    pinching: bool = False
    log: deque[str] = field(default_factory=lambda: deque(maxlen=6))

    def note(self, events: list[GestureEvent]) -> None:
        for ev in events:
            if ev.name != "pointer_move":
                self.log.append(ev.name if not ev.value else f"{ev.name} {ev.value:+.0f}")


def draw(
    frame: NDArray[np.uint8], hand: Hand | None, stats: Stats, state: OverlayState
) -> NDArray[np.uint8]:
    import cv2

    out: NDArray[np.uint8] = frame.copy()
    h, w = out.shape[:2]
    if hand is not None:
        px = [(int(x * w), int(y * h)) for x, y, _ in hand.pts]
        for a, b in _BONES:
            cv2.line(out, px[a], px[b], (80, 200, 80), 2)
        for p in px:
            cv2.circle(out, p, 3, (0, 255, 255), -1)

    if state.killed:
        label, color = "KILLED - press kill-switch to re-arm", (0, 0, 255)
    elif state.engaged:
        label, color = "ENGAGED", (0, 200, 0)
    else:
        label, color = "DISENGAGED - hold open palm 1s", (0, 165, 255)
    mode = "LIVE" if state.live else "DRY-RUN (no input sent)"
    lines = [
        f"{mode} | {label}",
        f"pose: {state.pose}{' (pinch)' if state.pinching else ''}",
        f"{stats.fps:4.1f} FPS | {stats.total_ms:4.1f} ms "
        f"(track {stats.track_ms:4.1f} + logic {stats.logic_ms:4.1f})",
        *list(state.log),
    ]
    for i, text in enumerate(lines):
        c = color if i == 0 else (255, 255, 255)
        cv2.putText(out, text, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, text, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out
