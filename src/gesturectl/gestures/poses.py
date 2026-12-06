"""Static hand poses from finger-extension flags."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gesturectl.landmarks import (
    FINGER_JOINTS,
    INDEX_MCP,
    PINKY_MCP,
    THUMB_IP,
    THUMB_TIP,
    WRIST,
    Hand,
)


class Pose(str, Enum):
    NONE = "none"
    UNKNOWN = "unknown"
    POINT = "point"  # index only
    PEACE = "peace"  # index + middle
    THREE = "three"  # index + middle + ring
    HORNS = "horns"  # index + pinky
    SHAKA = "shaka"  # thumb + pinky
    OPEN = "open"  # four fingers extended
    FIST = "fist"


NAMED_POSES = tuple(p for p in Pose if p not in (Pose.NONE, Pose.UNKNOWN))


@dataclass(frozen=True)
class Extension:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool


def finger_extended(hand: Hand, finger: str, ratio: float) -> bool:
    """A finger is extended when its tip is clearly farther from the wrist than its PIP joint.

    Wrist-distance ratios are rotation invariant, so the hand can point in any direction.
    """
    _, pip, _, tip = FINGER_JOINTS[finger]
    return hand.dist(WRIST, tip) > ratio * hand.dist(WRIST, pip)


def thumb_extended(hand: Hand, min_spread: float) -> bool:
    moving_away = hand.dist(THUMB_TIP, PINKY_MCP) > hand.dist(THUMB_IP, PINKY_MCP)
    return moving_away and hand.dist(THUMB_TIP, INDEX_MCP) / hand.size > min_spread


def extension(hand: Hand, extend_ratio: float, thumb_spread: float) -> Extension:
    return Extension(
        thumb=thumb_extended(hand, thumb_spread),
        index=finger_extended(hand, "index", extend_ratio),
        middle=finger_extended(hand, "middle", extend_ratio),
        ring=finger_extended(hand, "ring", extend_ratio),
        pinky=finger_extended(hand, "pinky", extend_ratio),
    )


def classify(e: Extension) -> Pose:
    i, m, r, p = e.index, e.middle, e.ring, e.pinky
    if i and m and r and p:
        return Pose.OPEN
    if e.thumb and p and not (i or m or r):
        return Pose.SHAKA
    if not (i or m or r or p):
        return Pose.FIST
    if i and not (m or r or p):
        return Pose.POINT
    if i and m and not (r or p):
        return Pose.PEACE
    if i and m and r and not p:
        return Pose.THREE
    if i and p and not (m or r):
        return Pose.HORNS
    return Pose.UNKNOWN


def pinch_ratio(hand: Hand, finger: str) -> float:
    """Thumb-tip to fingertip distance in palm sizes (about 0.1-0.2 when touching)."""
    return hand.dist(THUMB_TIP, FINGER_JOINTS[finger][3]) / hand.size
