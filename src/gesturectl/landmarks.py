"""Hand landmark types and (de)serialisation of recorded landmark sequences.

Coordinates are normalised image coordinates in the *user's view* (the camera frame is
mirrored before tracking), so +x is the user's right and +y is down.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# finger -> (mcp, pip, dip, tip)
FINGER_JOINTS: dict[str, tuple[int, int, int, int]] = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

NUM_LANDMARKS = 21


@dataclass(frozen=True, eq=False)
class Hand:
    """One tracked hand: 21 landmarks of shape (21, 3), a confidence and a handedness label."""

    pts: NDArray[np.float64]
    score: float = 1.0
    handedness: str = "Right"
    # width / height of the source frame. Normalised x and y have different pixel scales,
    # so distances must be aspect-corrected or a pinch looks different horizontally.
    aspect: float = 1.0

    def dist(self, a: int, b: int) -> float:
        dx = (self.pts[a, 0] - self.pts[b, 0]) * self.aspect
        dy = self.pts[a, 1] - self.pts[b, 1]
        return float(math.hypot(dx, dy))

    @property
    def size(self) -> float:
        """Palm size: wrist to middle-finger knuckle. Used to normalise every distance."""
        return max(self.dist(WRIST, MIDDLE_MCP), 1e-6)

    def xy(self, index: int) -> tuple[float, float]:
        return float(self.pts[index, 0]), float(self.pts[index, 1])


Frame = tuple[float, Hand | None]


def _hand_to_json(hand: Hand) -> dict[str, Any]:
    return {
        "score": round(hand.score, 4),
        "handedness": hand.handedness,
        "pts": [[round(float(v), 4) for v in p] for p in hand.pts],
    }


def save_sequence(path: Path, frames: list[Frame], aspect: float = 1.0) -> None:
    """Write a landmark sequence as compact JSON (the only data format allowed in git)."""
    payload = {
        "version": 1,
        "aspect": aspect,
        "frames": [
            {"t": round(t, 4), "hand": None if h is None else _hand_to_json(h)} for t, h in frames
        ],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def load_sequence(path: Path) -> list[Frame]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError(f"{path}: unsupported sequence version {data.get('version')!r}")
    aspect = float(data.get("aspect", 1.0))
    frames: list[Frame] = []
    for item in data["frames"]:
        raw = item["hand"]
        hand: Hand | None = None
        if raw is not None:
            pts = np.asarray(raw["pts"], dtype=np.float64)
            if pts.shape != (NUM_LANDMARKS, 3):
                raise ValueError(f"{path}: expected 21x3 landmarks, got {pts.shape}")
            hand = Hand(pts, float(raw["score"]), str(raw["handedness"]), aspect)
        frames.append((float(item["t"]), hand))
    return frames
