"""Synthetic landmark sequences for tests (no camera needed).

A hand is built in local "palm size" units (wrist at the origin, middle knuckle at y=-1, y up
is negative, like image coordinates), then scaled and translated into normalised frame
coordinates. Optional Gaussian jitter mimics tracker noise.
"""

from __future__ import annotations

import numpy as np

from gesturectl.landmarks import Frame, Hand

_MCP = {
    "index": (-0.38, -0.95),
    "middle": (0.0, -1.0),
    "ring": (0.35, -0.95),
    "pinky": (0.68, -0.85),
}
_LEN = {
    "index": (0.45, 0.28, 0.25),
    "middle": (0.5, 0.3, 0.27),
    "ring": (0.45, 0.28, 0.25),
    "pinky": (0.35, 0.2, 0.2),
}
_ORDER = ("index", "middle", "ring", "pinky")
_THUMB_CMC = (-0.3, -0.2)
_THUMB_MCP = (-0.55, -0.45)
_THUMB_OUT = ((-0.9, -0.65), (-1.2, -0.85))  # IP, TIP
_THUMB_TUCKED = ((-0.45, -0.75), (-0.2, -0.7))

# pose -> (extended fingers, thumb out?)
POSES: dict[str, tuple[tuple[str, ...], bool]] = {
    "point": (("index",), True),
    "peace": (("index", "middle"), False),
    "three": (("index", "middle", "ring"), False),
    "horns": (("index", "pinky"), False),
    "shaka": (("pinky",), True),
    "open": (("index", "middle", "ring", "pinky"), True),
    "fist": ((), False),
}


def _finger(name: str, extended: bool) -> list[tuple[float, float]]:
    mx, my = _MCP[name]
    if extended:
        l1, l2, l3 = _LEN[name]
        pip = (mx, my - l1)
        dip = (mx, pip[1] - l2)
        tip = (mx, dip[1] - l3)
    else:
        pip = (mx, my - 0.3)
        dip = (mx, pip[1] + 0.2)
        tip = (mx, dip[1] + 0.25)
    return [(mx, my), pip, dip, tip]


def local_hand(pose: str, pinch: tuple[str, float] | None = None, gap: float = 0.08) -> np.ndarray:
    """Local landmarks (21, 3) for a named pose, optionally with the thumb moving to a fingertip.

    ``pinch=(finger, u)``: thumb tip at fraction ``u`` of the way from its resting spot to
    ``gap`` palm sizes below that finger's tip (u=1 is touching).
    """
    extended, thumb_out = POSES[pose]
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    ip, tip = _THUMB_OUT if thumb_out else _THUMB_TUCKED
    fingers = {n: _finger(n, n in extended) for n in _ORDER}
    if pinch is not None:
        finger, u = pinch
        target = fingers[finger][3]
        goal = (target[0] + 0.02, target[1] + gap)
        tip = (tip[0] + (goal[0] - tip[0]) * u, tip[1] + (goal[1] - tip[1]) * u)
        ip = (
            _THUMB_MCP[0] + (tip[0] - _THUMB_MCP[0]) * 0.55,
            _THUMB_MCP[1] + (tip[1] - _THUMB_MCP[1]) * 0.55,
        )
    pts += [_THUMB_CMC, _THUMB_MCP, ip, tip]
    for n in _ORDER:
        pts += fingers[n]
    arr = np.zeros((21, 3))
    arr[:, :2] = np.asarray(pts)
    return arr


class Scenario:
    """Builds a timed sequence of frames. All motion is linear in time."""

    def __init__(self, fps: float = 30.0, noise: float = 0.0, seed: int = 0, scale: float = 0.18):
        self.fps = fps
        self.noise = noise
        self.scale = scale
        self.t = 0.0
        self.frames: list[Frame] = []
        self._rng = np.random.default_rng(seed)

    def _hand(
        self,
        pose: str,
        wrist: tuple[float, float],
        pinch: tuple[str, float] | None,
        score: float,
        handedness: str,
    ) -> Hand:
        pts = local_hand(pose, pinch) * self.scale
        pts[:, 0] += wrist[0]
        pts[:, 1] += wrist[1]
        if self.noise:
            pts[:, :2] += self._rng.normal(0.0, self.noise * self.scale, (21, 2))
        return Hand(pts, score, handedness, 1.0)

    def run(
        self,
        pose: str,
        secs: float,
        start: tuple[float, float] = (0.5, 0.85),
        end: tuple[float, float] | None = None,
        pinch: tuple[str, float, float] | None = None,
        score: float = 0.95,
        handedness: str = "Right",
    ) -> Scenario:
        """Hold or move a pose. ``pinch=(finger, u0, u1)`` animates the thumb closing/opening."""
        n = max(1, round(secs * self.fps))
        end = end or start
        for i in range(1, n + 1):
            a = i / n
            wrist = (start[0] + (end[0] - start[0]) * a, start[1] + (end[1] - start[1]) * a)
            p = None if pinch is None else (pinch[0], pinch[1] + (pinch[2] - pinch[1]) * a)
            self.frames.append((self.t, self._hand(pose, wrist, p, score, handedness)))
            self.t += 1.0 / self.fps
        return self

    def gap(self, secs: float) -> Scenario:
        for _ in range(max(1, round(secs * self.fps))):
            self.frames.append((self.t, None))
            self.t += 1.0 / self.fps
        return self
