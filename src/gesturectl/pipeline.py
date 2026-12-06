"""Glue: safety gate -> recognizer -> executor. Pure logic, no camera and no OS code."""

from __future__ import annotations

import threading

from gesturectl.actions import Executor
from gesturectl.backends.base import InputBackend
from gesturectl.config import Config
from gesturectl.events import STOP_EVENTS, GestureEvent
from gesturectl.gestures.recognizer import Recognizer
from gesturectl.landmarks import Hand
from gesturectl.safety import SafetyController


class Pipeline:
    def __init__(self, cfg: Config, backend: InputBackend) -> None:
        self.cfg = cfg
        self.backend = backend
        self.safety = SafetyController(cfg.safety, cfg.pose.extend_ratio, cfg.pose.thumb_spread)
        self.recognizer = Recognizer(cfg)
        self.executor = Executor(backend, cfg.bindings)
        self._kill_requested = threading.Event()

    def request_kill(self) -> None:
        """Thread-safe: called from the global hotkey listener. Toggles kill / re-arm."""
        self._kill_requested.set()

    def kill_now(self, t: float) -> list[GestureEvent]:
        """Kill (never toggles back). Used when the OS fail-safe fires."""
        if self.safety.killed:
            return []
        events = self.safety.kill(t) + self.recognizer.lose(t)
        for ev in events:
            self.executor.handle(ev)
        self.executor.release_all()
        return events

    def step(self, hand: Hand | None, t: float) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        if self._kill_requested.is_set():
            self._kill_requested.clear()
            if self.safety.killed:
                self.safety.rearm()
            else:
                events += self.safety.kill(t)
                events += self.recognizer.lose(t)

        gated, safety_events = self.safety.process(hand, t)
        events += safety_events
        if any(e.name == "disengaged" for e in safety_events):
            events += self.recognizer.lose(t)
        elif not self.safety.killed:
            events += self.recognizer.update(gated, t)

        for ev in events:
            self.executor.handle(ev)
        if any(ev.name in STOP_EVENTS for ev in events):
            self.executor.release_all()
        self.executor.tick(t)
        return events

    def shutdown(self) -> None:
        """Always release held input, even after an exception."""
        try:
            self.executor.release_all()
        finally:
            self.backend.close()
