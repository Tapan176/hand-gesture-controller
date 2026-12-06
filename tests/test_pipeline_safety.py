from __future__ import annotations

import pytest

from conftest import make_cfg, names, run_pipeline
from gesturectl.backends.base import UnsupportedAction
from gesturectl.backends.dryrun import DryRunBackend
from gesturectl.pipeline import Pipeline
from synth import Scenario

DISENGAGED = make_cfg()  # start_engaged: false (the default)


def test_nothing_happens_before_engaging() -> None:
    s = Scenario().run("point", 1.0, start=(0.4, 0.85), end=(0.6, 0.85))
    s.run("point", 0.1, pinch=("index", 0.0, 1.0)).run("point", 0.1, pinch=("index", 1.0, 0.0))
    _, backend, events = run_pipeline(s.frames, DISENGAGED)
    assert backend.calls == []
    assert "pointer_move" not in names(events)


def test_open_palm_hold_engages_then_pointer_works() -> None:
    s = Scenario().run("open", 1.3).run("point", 1.0, start=(0.4, 0.85), end=(0.6, 0.85))
    pipe, backend, events = run_pipeline(s.frames, DISENGAGED)
    assert names(events).count("engaged") == 1
    assert pipe.safety.engaged
    assert "move_pointer" in backend.names()


def test_short_open_palm_does_not_engage() -> None:
    s = Scenario().run("open", 0.5).run("point", 1.0)
    pipe, backend, _ = run_pipeline(s.frames, DISENGAGED)
    assert not pipe.safety.engaged and backend.calls == []


def test_fist_hold_disengages_and_stops_input() -> None:
    s = Scenario().run("point", 0.6).run("fist", 1.3).run("point", 1.0)
    pipe, backend, events = run_pipeline(s.frames)
    assert "disengaged" in names(events)
    assert not pipe.safety.engaged
    moves_after = [e for e in events if e.name == "pointer_move" and e.t > 2.0]
    assert moves_after == []
    assert backend.held_buttons == set() and backend.held_keys == set()


def test_low_confidence_hand_produces_no_input() -> None:
    s = Scenario().run("point", 1.0, score=0.3)
    s.run("point", 0.1, pinch=("index", 0.0, 1.0), score=0.3)
    s.run("point", 0.1, pinch=("index", 1.0, 0.0), score=0.3)
    _, backend, events = run_pipeline(s.frames)
    assert backend.calls == [] and events == []


def test_wrong_hand_is_ignored() -> None:
    s = Scenario().run("point", 1.0, handedness="Left")
    _, backend, _ = run_pipeline(s.frames)
    assert backend.calls == []
    _, backend, _ = run_pipeline(s.frames, make_cfg(safety={"start_engaged": True, "hand": "Any"}))
    assert "move_pointer" in backend.names()


def test_click_lands_on_the_pre_pinch_anchor() -> None:
    s = Scenario().run("point", 0.6, start=(0.4, 0.85), end=(0.5, 0.85))
    s.run("point", 0.1, start=(0.5, 0.85), end=(0.51, 0.85), pinch=("index", 0.0, 1.0))
    s.run("point", 0.05, start=(0.51, 0.85), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.51, 0.85), pinch=("index", 1.0, 0.0)).run(
        "point", 0.3, start=(0.51, 0.85)
    )
    pipe, backend, events = run_pipeline(s.frames)
    click = next(e for e in events if e.name == "click_left")
    assert click.pos is not None
    anchor_px = pipe.executor._to_px(click.pos)
    calls = backend.calls
    idx = calls.index(("click", ("left",)))
    last_move = next(c for c in reversed(calls[:idx]) if c[0] == "move_pointer")
    assert last_move[1] == anchor_px  # cursor sits on the anchor when the click fires


def test_drag_maps_to_button_down_move_button_up() -> None:
    s = Scenario().run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.8, start=(0.5, 0.85), end=(0.6, 0.85), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.6, 0.85), pinch=("index", 1.0, 0.0)).run(
        "point", 0.3, start=(0.6, 0.85)
    )
    _, backend, _ = run_pipeline(s.frames)
    seq = [n for n in backend.names() if n in ("button_down", "button_up", "click")]
    assert seq == ["button_down", "button_up"]
    assert backend.held_buttons == set()


def test_hand_lost_mid_drag_escapes_and_releases_the_button() -> None:
    s = Scenario().run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.6, pinch=("index", 1.0, 1.0)).gap(0.8)
    _, backend, _ = run_pipeline(s.frames)
    assert backend.held_buttons == set()
    calls = backend.calls
    down = calls.index(("button_down", ("left",)))
    up = calls.index(("button_up", ("left",)))
    assert ("key_down", ("esc",)) in calls[down:up]  # cancelled while still held


def test_alt_tab_holds_alt_and_releases_it_on_pose_exit() -> None:
    s = Scenario().run("three", 0.5, start=(0.35, 0.85))
    s.run("three", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("three", 0.3, start=(0.65, 0.85))
    pipe, backend, _ = run_pipeline(s.frames)
    assert "alt" in backend.held_keys  # still in the pose: the switcher stays open
    more = Scenario()
    more.t = s.t
    more.run("fist", 0.4)
    for t, h in more.frames:
        pipe.step(h, t)
    assert "alt" not in backend.held_keys
    downs = [c for c in backend.calls if c[0] == "key_down"]
    assert downs[0] == ("key_down", ("alt",)) and ("key_down", ("tab",)) in downs


def test_alt_is_released_after_the_hold_timeout_without_more_swipes() -> None:
    s = Scenario().run("three", 0.5, start=(0.35, 0.85))
    s.run("three", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("three", 2.5, start=(0.65, 0.85))
    _, backend, _ = run_pipeline(s.frames)
    assert "alt" not in backend.held_keys


def test_left_swipe_sends_shift_tab_while_holding_alt() -> None:
    s = Scenario().run("three", 0.5, start=(0.65, 0.85))
    s.run("three", 0.25, start=(0.65, 0.85), end=(0.35, 0.85)).run("three", 0.2, start=(0.35, 0.85))
    _, backend, _ = run_pipeline(s.frames)
    keys = [c[1][0] for c in backend.calls if c[0] == "key_down"]
    assert keys[:3] == ["alt", "shift", "tab"]


def test_tab_swipe_sends_ctrl_tab() -> None:
    s = Scenario().run("peace", 0.5, start=(0.35, 0.85))
    s.run("peace", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("peace", 0.2, start=(0.65, 0.85))
    _, backend, _ = run_pipeline(s.frames)
    assert [c[1][0] for c in backend.calls if c[0] == "key_down"] == ["ctrl", "tab"]
    assert backend.held_keys == set()


def test_volume_and_zoom_and_show_desktop_reach_the_backend() -> None:
    s = (
        Scenario()
        .run("shaka", 0.5, start=(0.5, 0.8))
        .run("shaka", 1.0, start=(0.5, 0.8), end=(0.5, 0.6))
    )
    _, backend, _ = run_pipeline(s.frames)
    assert ("key_down", ("volume_up",)) in backend.calls

    z = (
        Scenario()
        .run("horns", 0.5, start=(0.5, 0.8))
        .run("horns", 1.0, start=(0.5, 0.8), end=(0.5, 0.6))
    )
    _, backend, _ = run_pipeline(z.frames)
    assert ("key_down", ("ctrl",)) in backend.calls
    assert any(c[0] == "scroll" and c[1][1] > 0 for c in backend.calls)
    assert backend.held_keys == set()

    o = (
        Scenario()
        .run("open", 0.5, start=(0.5, 0.5))
        .run("open", 0.25, start=(0.5, 0.5), end=(0.5, 0.82))
    )
    _, backend, _ = run_pipeline(o.frames)
    assert [c[1][0] for c in backend.calls if c[0] == "key_down"] == ["win", "d"]


def test_kill_switch_releases_everything_and_blocks_until_rearmed() -> None:
    backend = DryRunBackend(quiet=True)
    pipe = Pipeline(make_cfg(safety={"start_engaged": True}), backend)
    s = Scenario().run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.6, pinch=("index", 1.0, 1.0))
    for t, h in s.frames:
        pipe.step(h, t)
    assert "left" in backend.held_buttons  # mid-drag

    pipe.request_kill()
    t = s.t
    ev = pipe.step(s.frames[-1][1], t)
    assert "killed" in names(ev)
    assert backend.held_buttons == set() and backend.held_keys == set()

    n = len(backend.calls)
    after = Scenario()
    after.t = t + 0.05
    after.run("point", 1.0, start=(0.3, 0.85), end=(0.7, 0.85))
    for tt, h in after.frames:
        pipe.step(h, tt)
    assert len(backend.calls) == n  # killed: absolutely no input

    pipe.request_kill()  # second press re-arms, but the user is still disengaged
    t2 = after.t
    pipe.step(None, t2)
    assert not pipe.safety.killed and not pipe.safety.engaged
    more = Scenario()
    more.t = t2 + 0.05
    more.run("point", 1.0)
    for tt, h in more.frames:
        pipe.step(h, tt)
    assert len(backend.calls) == n  # still nothing until an engage gesture


def test_shutdown_releases_held_input() -> None:
    backend = DryRunBackend(quiet=True)
    pipe = Pipeline(make_cfg(safety={"start_engaged": True}), backend)
    backend.key_down("alt")
    backend.button_down("left")
    pipe.shutdown()
    assert backend.held_keys == set() and backend.held_buttons == set()


def test_unsupported_action_is_logged_not_fatal(caplog: pytest.LogCaptureFixture) -> None:
    # Android has no hotkeys: a Windows-style binding must not crash the loop.
    cfg = make_cfg(
        profile="android",
        bindings={"peace_swipe_right": {"action": "hotkey", "keys": ["ctrl", "tab"]}},
        safety={"start_engaged": True},
    )

    class NoKeys(DryRunBackend):
        def key_down(self, key: str) -> None:
            raise UnsupportedAction("key_down")

    pipe = Pipeline(cfg, NoKeys(quiet=True))
    s = Scenario().run("peace", 0.5, start=(0.35, 0.85))
    s.run("peace", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("peace", 0.2, start=(0.65, 0.85))
    with caplog.at_level("WARNING"):
        for t, h in s.frames:
            pipe.step(h, t)
    assert "cannot run 'hotkey'" in caplog.text
