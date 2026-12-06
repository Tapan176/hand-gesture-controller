"""Hand tracking with the MediaPipe Tasks HandLandmarker (CPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from gesturectl.landmarks import NUM_LANDMARKS, Hand


class Tracker(Protocol):
    def detect(self, frame_bgr: NDArray[np.uint8], t: float) -> Hand | None: ...


class HandTracker:
    """Returns the single most confident hand per frame, in the frame's own (mirrored) view.

    Feed it the *mirrored* frame: MediaPipe's handedness label assumes a selfie-style image, so
    "Right" then means the user's right hand.
    """

    def __init__(
        self,
        model_path: Path,
        min_detection: float = 0.5,
        min_presence: float = 0.5,
        min_tracking: float = 0.5,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"{model_path} not found. Run: python scripts/download_weights.py"
            )
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp: Any = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr: NDArray[np.uint8], t: float) -> Hand | None:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t * 1000), self._last_ms + 1)  # MediaPipe needs strictly rising stamps
        self._last_ms = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        lm = result.hand_landmarks[0]
        if len(lm) != NUM_LANDMARKS:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)
        label = result.handedness[0][0]
        h, w = frame_bgr.shape[:2]
        return Hand(pts, float(label.score), str(label.category_name), w / h)

    def close(self) -> None:
        self._landmarker.close()
