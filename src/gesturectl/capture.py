"""Threaded webcam capture that always hands out the newest frame.

Reading in a separate thread and keeping only the latest frame means a slow processing step
drops frames instead of building up a backlog, which would show up as growing input lag.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
        api: str = "auto",
    ) -> None:
        self._index, self._size, self._fps, self._mirror = index, (width, height), fps, mirror
        self._api = api
        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._frame: Image | None = None
        self._stamp = 0.0
        self._seq = 0
        self._seen = 0
        self._running = False

    @property
    def aspect(self) -> float:
        return self._size[0] / self._size[1]

    def start(self) -> None:
        import cv2

        # Media Foundation holds 30 fps on webcams where DirectShow drops to ~7 fps in dim
        # light (measured), so it is the Windows default. DirectShow stays selectable.
        apis = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}
        name = self._api if self._api != "auto" else ("msmf" if sys.platform == "win32" else "any")
        cap = cv2.VideoCapture(self._index, apis[name])
        if not cap.isOpened():
            raise CameraError(f"cannot open camera {self._index} (api {name})")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import cv2

        while self._running:
            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            if self._mirror:
                frame = cv2.flip(frame, 1)  # the user's view: right hand on the right
            with self._cond:
                self._frame, self._stamp = frame, now
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0) -> tuple[Image, float] | None:
        """Block for a frame newer than the last one returned; None on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._seen, timeout):
                return None
            self._seen = self._seq
            assert self._frame is not None
            return self._frame, self._stamp

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
