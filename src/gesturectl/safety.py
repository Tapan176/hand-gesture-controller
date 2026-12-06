"""Safety gate: nothing reaches the recognizer unless the user is engaged and the hand is trusted.

- Starts disengaged (unless configured otherwise): hold an open palm to engage, a fist to
  disengage.
- Hands below the confidence threshold, or of the wrong handedness, count as "no hand".
- A kill switch force-disengages and ignores all input until it is re-armed.
"""

from __future__ import annotations

from gesturectl.config import SafetyCfg
from gesturectl.events import GestureEvent
from gesturectl.gestures.poses import Pose, classify, extension
from gesturectl.landmarks import Hand

# A held pose survives this long without matching (tracking flicker) before the hold resets.
_FLICKER_TOLERANCE_S = 0.15


class _HoldTimer:
    def __init__(self, hold_s: float) -> None:
        self._hold_s = hold_s
        self._since: float | None = None
        self._last_match = 0.0

    def reset(self) -> None:
        self._since = None

    def update(self, matching: bool, t: float) -> bool:
        if matching:
            if self._since is None:
                self._since = t
            self._last_match = t
            if t - self._since >= self._hold_s:
                self._since = None
                return True
        elif self._since is not None and t - self._last_match > _FLICKER_TOLERANCE_S:
            self._since = None
        return False


class SafetyController:
    def __init__(self, cfg: SafetyCfg, extend_ratio: float, thumb_spread: float) -> None:
        self._cfg = cfg
        self._ratio = extend_ratio
        self._spread = thumb_spread
        self.engaged = cfg.start_engaged
        self.killed = False
        self._engage = _HoldTimer(cfg.engage_hold_s)
        self._disengage = _HoldTimer(cfg.disengage_hold_s)

    def trusted(self, hand: Hand | None) -> Hand | None:
        if hand is None or hand.score < self._cfg.min_confidence:
            return None
        if self._cfg.hand != "Any" and hand.handedness != self._cfg.hand:
            return None
        return hand

    def kill(self, t: float) -> list[GestureEvent]:
        self.killed = True
        self.engaged = False
        self._engage.reset()
        self._disengage.reset()
        return [GestureEvent("killed", t)]

    def rearm(self) -> None:
        """Leave the killed state. The user must still engage with a gesture."""
        self.killed = False

    def process(self, hand: Hand | None, t: float) -> tuple[Hand | None, list[GestureEvent]]:
        """Return the hand the recognizer may see (or None) and any safety events."""
        hand = self.trusted(hand)
        if self.killed:
            return None, []
        if hand is None:
            return None, []
        pose = classify(extension(hand, self._ratio, self._spread))
        if not self.engaged:
            if self._engage.update(pose == Pose.OPEN, t):
                self.engaged = True
                self._disengage.reset()
                return None, [GestureEvent("engaged", t)]
            return None, []
        if self._disengage.update(pose == Pose.FIST, t):
            self.engaged = False
            self._engage.reset()
            return None, [GestureEvent("disengaged", t)]
        return hand, []
