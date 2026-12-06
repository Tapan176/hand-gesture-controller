"""The live loop: camera -> tracker -> pipeline -> backend, with timing and a preview window."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gesturectl.backends.base import FailSafeTriggered, InputBackend
from gesturectl.config import Config
from gesturectl.events import GestureEvent
from gesturectl.landmarks import Hand
from gesturectl.overlay import OverlayState, Stats, draw
from gesturectl.pipeline import Pipeline
from gesturectl.tracking import Tracker

log = logging.getLogger(__name__)


class App:
    """One frame of work, separated from camera and window code so it is testable."""

    def __init__(self, pipeline: Pipeline, tracker: Tracker, live: bool) -> None:
        self.pipeline = pipeline
        self.tracker = tracker
        self.stats = Stats()
        self.state = OverlayState(live=live)
        self.hand: Hand | None = None

    def process(self, frame: NDArray[np.uint8], t: float) -> list[GestureEvent]:
        t0 = time.perf_counter()
        self.hand = self.tracker.detect(frame, t)
        t1 = time.perf_counter()
        try:
            events = self.pipeline.step(self.hand, t)
        except FailSafeTriggered:
            log.error("fail-safe triggered (mouse in a screen corner): killing input")
            events = self.pipeline.kill_now(t)
        t2 = time.perf_counter()
        self.stats.update((t1 - t0) * 1000, (t2 - t1) * 1000, t2)
        safety = self.pipeline.safety
        self.state.engaged, self.state.killed = safety.engaged, safety.killed
        self.state.pose = self.pipeline.recognizer.pose.value
        self.state.pinching = self.pipeline.recognizer.pinching
        self.state.note(events)
        return events


def run_live(
    cfg: Config,
    backend: InputBackend,
    live: bool,
    camera_index: int,
    camera_api: str,
    model_path: Path,
    show_window: bool,
    max_seconds: float | None = None,
    make_killswitch: Callable[[Callable[[], None]], Any] | None = None,
) -> int:
    import cv2

    from gesturectl.capture import Camera
    from gesturectl.tracking import HandTracker

    pipeline = Pipeline(cfg, backend)
    tracker = HandTracker(model_path)
    camera = Camera(camera_index, api=camera_api)
    app = App(pipeline, tracker, live)
    killswitch = make_killswitch(pipeline.request_kill) if make_killswitch else None
    try:
        camera.start()
        if killswitch is not None:
            killswitch.start()
        log.info(
            "running (%s). Hold an open palm for %.1fs to engage; kill switch: %s",
            "LIVE" if live else "dry-run",
            cfg.safety.engage_hold_s,
            cfg.safety.kill_switch,
        )
        started = time.monotonic()
        while max_seconds is None or time.monotonic() - started < max_seconds:
            item = camera.read()
            if item is None:
                log.warning("no camera frame for 1s")
                continue
            frame, t = item
            app.process(frame, t)
            if show_window:
                cv2.imshow(
                    "gesturectl (q / Esc quits)", draw(frame, app.hand, app.stats, app.state)
                )
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if killswitch is not None:
            killswitch.stop()
        camera.stop()
        tracker.close()
        pipeline.shutdown()  # always releases held keys and buttons
        if show_window:
            cv2.destroyAllWindows()
    s = app.stats
    log.info(
        "avg %.1f FPS, %.1f ms/frame (track %.1f, logic %.1f)",
        s.fps,
        s.total_ms,
        s.track_ms,
        s.logic_ms,
    )
    return 0
