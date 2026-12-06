"""Abstract gesture events: what the recognizer emits and the action mapping consumes."""

from __future__ import annotations

from dataclasses import dataclass

from gesturectl.gestures.poses import NAMED_POSES

DIRECTIONS = ("left", "right", "up", "down")


@dataclass(frozen=True)
class GestureEvent:
    name: str
    t: float
    # Signed step count for continuous gestures (scroll / volume / zoom); +1 = hand moved up.
    value: float = 0.0
    # Normalised screen position (0..1, user's view) for pointer, click and drag events.
    pos: tuple[float, float] | None = None


# Events that stop everything: the executor releases every held key and button after them.
STOP_EVENTS = frozenset({"hand_lost", "disengaged", "killed"})


def known_event_names() -> frozenset[str]:
    names = {
        "pointer_move",
        "click_left",
        "click_right",
        "drag_start",
        "drag_end",
        "drag_cancel",
        "scroll",
        "volume",
        "zoom",
        "hand_lost",
        "engaged",
        "disengaged",
        "killed",
    }
    for pose in NAMED_POSES:
        names.add(f"enter_{pose.value}")
        names.add(f"exit_{pose.value}")
        for d in DIRECTIONS:
            names.add(f"{pose.value}_swipe_{d}")
    return frozenset(names)
