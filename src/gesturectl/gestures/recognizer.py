"""Gesture recognizer: landmarks in, abstract `GestureEvent`s out.

A per-frame state machine over: static pose (debounced), pinch (hysteresis, click vs drag),
swipes and axis steppers. Time is always passed in, so behaviour is deterministic in tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from gesturectl.config import Config
from gesturectl.events import GestureEvent
from gesturectl.filters import OneEuro2D
from gesturectl.gestures.motion import AxisStepper, SwipeDetector
from gesturectl.gestures.poses import (
    Extension,
    Pose,
    classify,
    extension,
    pinch_ratio,
)
from gesturectl.landmarks import INDEX_TIP, MIDDLE_MCP, Hand

# Poses from which a pinch may start (and never with ring/pinky out): a fist or an open hand
# can have the thumb near the fingertips without meaning "click".
_PINCH_FROM = frozenset({Pose.POINT, Pose.PEACE, Pose.UNKNOWN})
_INACTIVE = (Pose.NONE, Pose.UNKNOWN)

Pos = tuple[float, float]


@dataclass
class _Pinch:
    finger: str
    t0: float
    anchor: Pos
    dragging: bool = False
    offset: Pos = (0.0, 0.0)
    off_since: float | None = None


def _clamp01(v: float) -> float:
    return min(max(v, 0.0), 1.0)


class Recognizer:
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        sm = cfg.pointer.smoothing
        self._ptr_filter = OneEuro2D(sm.min_cutoff, sm.beta, sm.d_cutoff)
        pm = cfg.swipe.palm_smoothing
        self._palm_filter = OneEuro2D(pm.min_cutoff, pm.beta, pm.d_cutoff)
        self._swipe = SwipeDetector(cfg.swipe)
        self._scroll = AxisStepper(cfg.axis.scroll_step)
        self._volume = AxisStepper(cfg.axis.volume_step)
        self._zoom = AxisStepper(cfg.axis.zoom_step)
        self.reset()

    # -- lifecycle ------------------------------------------------------------------------
    def reset(self) -> None:
        self._stable = Pose.NONE
        self._cand = Pose.NONE
        self._cand_since = 0.0
        self._last_seen: float | None = None
        self._hist: deque[tuple[float, Pos]] = deque()
        self._pinch: _Pinch | None = None
        self._pinch_since: float | None = None
        self._pinch_finger = "index"
        self._ptr_filter.reset()
        self._palm_filter.reset()
        self._swipe.reset()
        for stepper in (self._scroll, self._volume, self._zoom):
            stepper.reset()

    @property
    def pose(self) -> Pose:
        return self._stable

    @property
    def pinching(self) -> bool:
        return self._pinch is not None

    def lose(self, t: float) -> list[GestureEvent]:
        """The hand is gone: cancel any drag, close the pose, and forget all state."""
        out: list[GestureEvent] = []
        if self._pinch is not None and self._pinch.dragging:
            out.append(GestureEvent("drag_cancel", t))
        if self._stable not in _INACTIVE:
            out.append(GestureEvent(f"exit_{self._stable.value}", t))
        if self._last_seen is not None:
            out.append(GestureEvent("hand_lost", t))
        self.reset()
        return out

    # -- per frame ------------------------------------------------------------------------
    def update(self, hand: Hand | None, t: float) -> list[GestureEvent]:
        if hand is None:
            if self._last_seen is None:
                return []
            if t - self._last_seen > self._cfg.safety.hand_lost_grace_s:
                return self.lose(t)
            return []  # brief dropout: hold state, emit nothing

        self._last_seen = t
        out: list[GestureEvent] = []
        cfg = self._cfg
        ext = extension(hand, cfg.pose.extend_ratio, cfg.pose.thumb_spread)

        ptr = self._pointer_pos(hand, t)
        self._hist.append((t, ptr))
        horizon = cfg.pointer.anchor_lookback_s + 0.3
        while self._hist and t - self._hist[0][0] > horizon:
            self._hist.popleft()
        px, py = hand.xy(MIDDLE_MCP)
        palm = self._palm_filter(px, py, t)

        self._update_pinch(hand, ext, t, ptr, out)
        if self._pinch is None:
            self._update_pose(classify(ext), t, out)
        self._run_mode(palm, ptr, t, out)
        return out

    # -- pointer --------------------------------------------------------------------------
    def _pointer_pos(self, hand: Hand, t: float) -> Pos:
        x0, y0, x1, y1 = self._cfg.pointer.box
        ix, iy = hand.xy(INDEX_TIP)
        fx, fy = self._ptr_filter(ix, iy, t)
        return _clamp01((fx - x0) / (x1 - x0)), _clamp01((fy - y0) / (y1 - y0))

    def _anchor_at(self, t_onset: float) -> Pos:
        """Pointer position from just before the pinch began (the tip moves while pinching)."""
        target = t_onset - self._cfg.pointer.anchor_lookback_s
        for ts, pos in self._hist:
            if ts >= target:
                return pos
        return self._hist[-1][1]

    # -- pinch ----------------------------------------------------------------------------
    def _update_pinch(
        self, hand: Hand, ext: Extension, t: float, ptr: Pos, out: list[GestureEvent]
    ) -> None:
        cfg = self._cfg.pinch
        ratios = {"index": pinch_ratio(hand, "index"), "middle": pinch_ratio(hand, "middle")}
        p = self._pinch

        if p is None:
            finger = min(ratios, key=lambda f: ratios[f])
            allowed = self._stable in _PINCH_FROM and not ext.ring and not ext.pinky
            if not (allowed and ratios[finger] < cfg.close_below):
                self._pinch_since = None
                return
            if self._pinch_since is None or finger != self._pinch_finger:
                self._pinch_since, self._pinch_finger = t, finger
                return
            if t - self._pinch_since >= cfg.confirm_s:
                self._pinch = _Pinch(finger, self._pinch_since, self._anchor_at(self._pinch_since))
                self._pinch_since = None
            return

        if ratios[p.finger] > cfg.open_above:
            if p.off_since is None:
                p.off_since = t
            if t - p.off_since >= cfg.release_s:
                self._end_pinch(p, t, ptr, out)
                return
        else:
            p.off_since = None

        if p.finger == "index" and not p.dragging and t - p.t0 >= cfg.drag_hold_s:
            p.dragging = True
            p.offset = (p.anchor[0] - ptr[0], p.anchor[1] - ptr[1])
            out.append(GestureEvent("drag_start", t, pos=p.anchor))

    def _end_pinch(self, p: _Pinch, t: float, ptr: Pos, out: list[GestureEvent]) -> None:
        self._pinch = None
        if p.dragging:
            out.append(GestureEvent("drag_end", t, pos=self._drag_pos(p, ptr)))
        elif (p.off_since if p.off_since is not None else t) - p.t0 < self._cfg.pinch.drag_hold_s:
            name = "click_left" if p.finger == "index" else "click_right"
            out.append(GestureEvent(name, t, pos=p.anchor))
        # A long middle-finger pinch has no meaning and is dropped.

    @staticmethod
    def _drag_pos(p: _Pinch, ptr: Pos) -> Pos:
        return _clamp01(ptr[0] + p.offset[0]), _clamp01(ptr[1] + p.offset[1])

    # -- stable pose ----------------------------------------------------------------------
    def _update_pose(self, raw: Pose, t: float, out: list[GestureEvent]) -> None:
        if raw != self._cand:
            self._cand, self._cand_since = raw, t
        if raw != self._stable and t - self._cand_since >= self._cfg.pose.hold_s:
            if self._stable not in _INACTIVE:
                out.append(GestureEvent(f"exit_{self._stable.value}", t))
            self._stable = raw
            self._swipe.reset()
            for stepper in (self._scroll, self._volume, self._zoom):
                stepper.reset()
            if raw not in _INACTIVE:
                out.append(GestureEvent(f"enter_{raw.value}", t))

    # -- per-mode behaviour ---------------------------------------------------------------
    def _run_mode(self, palm: Pos, ptr: Pos, t: float, out: list[GestureEvent]) -> None:
        p = self._pinch
        if p is not None:
            if p.dragging:
                out.append(GestureEvent("pointer_move", t, pos=self._drag_pos(p, ptr)))
            return  # pointer is frozen while pinching, until a drag starts
        if self._pinch_since is not None:
            return  # a pinch is forming: freeze now so the cursor cannot slip off the target

        pose = self._stable
        if pose == Pose.POINT:
            out.append(GestureEvent("pointer_move", t, pos=ptr))
            return

        allowed = self._cfg.swipe.directions.get(pose.value)
        if allowed:
            direction = self._swipe.update(palm[0], palm[1], t, allowed)
            if direction:
                out.append(GestureEvent(f"{pose.value}_swipe_{direction}", t))
                self._scroll.rebase(palm[1])

        if pose == Pose.PEACE:
            self._axis(self._scroll, "scroll", palm[1], t, out)
        elif pose == Pose.SHAKA:
            self._axis(self._volume, "volume", palm[1], t, out)
        elif pose == Pose.HORNS:
            self._axis(self._zoom, "zoom", palm[1], t, out)

    def _axis(
        self, stepper: AxisStepper, name: str, y: float, t: float, out: list[GestureEvent]
    ) -> None:
        if self._swipe.cooling(t):
            stepper.rebase(y)  # a swipe must not also scroll
            return
        steps = stepper.update(y)
        if steps:
            out.append(GestureEvent(name, t, value=float(steps)))
