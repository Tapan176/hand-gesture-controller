from __future__ import annotations

from typing import Any

import pytest

from gesturectl.backends.dryrun import DryRunBackend
from gesturectl.config import Config, load_config
from gesturectl.events import GestureEvent
from gesturectl.gestures.recognizer import Recognizer
from gesturectl.landmarks import Frame
from gesturectl.pipeline import Pipeline


@pytest.fixture
def cfg() -> Config:
    return load_config()


def make_cfg(profile: str = "windows", **overrides: Any) -> Config:
    return load_config(profile=profile, overrides=overrides)


def run_recognizer(frames: list[Frame], cfg: Config | None = None) -> list[GestureEvent]:
    rec = Recognizer(cfg or load_config())
    out: list[GestureEvent] = []
    for t, hand in frames:
        out += rec.update(hand, t)
    return out


def run_pipeline(
    frames: list[Frame], cfg: Config | None = None
) -> tuple[Pipeline, DryRunBackend, list[GestureEvent]]:
    backend = DryRunBackend(quiet=True)
    pipe = Pipeline(cfg or make_cfg(safety={"start_engaged": True}), backend)
    out: list[GestureEvent] = []
    for t, hand in frames:
        out += pipe.step(hand, t)
    return pipe, backend, out


def names(events: list[GestureEvent]) -> list[str]:
    return [e.name for e in events]
