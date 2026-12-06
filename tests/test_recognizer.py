from __future__ import annotations

from conftest import names, run_recognizer
from synth import Scenario


def point_then(s: Scenario) -> Scenario:
    return s.run("point", 0.5)


def test_pointer_follows_index_tip_inside_box() -> None:
    s = Scenario(noise=0.003).run("point", 1.0, start=(0.4, 0.85), end=(0.6, 0.85))
    ev = [e for e in run_recognizer(s.frames) if e.name == "pointer_move"]
    assert ev
    xs = [e.pos[0] for e in ev if e.pos]
    assert all(0.0 <= x <= 1.0 for x in xs)
    assert xs[-1] > xs[0] + 0.2  # moves right with the hand
    assert names(run_recognizer(s.frames))[0] == "enter_point"


def test_quick_pinch_is_one_left_click_at_the_pre_pinch_position() -> None:
    s = Scenario(noise=0.002)
    s.run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.05, pinch=("index", 1.0, 1.0)).run("point", 0.1, pinch=("index", 1.0, 0.0))
    s.run("point", 0.4)
    ev = run_recognizer(s.frames)
    assert names(ev).count("click_left") == 1
    assert "drag_start" not in names(ev)
    click = next(e for e in ev if e.name == "click_left")
    before = [e for e in ev if e.name == "pointer_move" and e.t < click.t - 0.4]
    assert click.pos is not None and before[-1].pos is not None
    assert abs(click.pos[0] - before[-1].pos[0]) < 0.05
    assert abs(click.pos[1] - before[-1].pos[1]) < 0.05


def test_pointer_is_frozen_while_pinching() -> None:
    s = Scenario()
    s.run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.2, start=(0.5, 0.85), end=(0.52, 0.85), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.52, 0.85), pinch=("index", 1.0, 0.0))
    ev = run_recognizer(s.frames)
    click_t = next(e.t for e in ev if e.name == "click_left")
    pinch_start = 0.66  # the frame where the thumb first comes within the close threshold
    assert not [e for e in ev if e.name == "pointer_move" and pinch_start < e.t < click_t]


def test_quick_middle_pinch_is_right_click() -> None:
    s = Scenario().run("peace", 0.6).run("peace", 0.1, pinch=("middle", 0.0, 1.0))
    s.run("peace", 0.05, pinch=("middle", 1.0, 1.0)).run("peace", 0.1, pinch=("middle", 1.0, 0.0))
    s.run("peace", 0.4)
    assert names(run_recognizer(s.frames)).count("click_right") == 1


def test_pinch_and_hold_is_a_drag_not_a_click() -> None:
    s = Scenario().run("point", 0.6, start=(0.45, 0.85))
    s.run("point", 0.1, start=(0.45, 0.85), pinch=("index", 0.0, 1.0))
    s.run("point", 0.9, start=(0.45, 0.85), end=(0.6, 0.8), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.6, 0.8), pinch=("index", 1.0, 0.0)).run(
        "point", 0.4, start=(0.6, 0.8)
    )
    ev = run_recognizer(s.frames)
    seq = names(ev)
    assert seq.count("drag_start") == 1 and seq.count("drag_end") == 1
    assert "click_left" not in seq and "drag_cancel" not in seq
    start = next(e for e in ev if e.name == "drag_start")
    end = next(e for e in ev if e.name == "drag_end")
    assert start.pos is not None and end.pos is not None
    assert end.pos[0] > start.pos[0] + 0.15  # the drop is where the hand moved to
    moves = [e for e in ev if e.name == "pointer_move" and start.t <= e.t <= end.t]
    assert moves  # the cursor follows the hand during the drag


def test_hand_lost_mid_drag_cancels_after_grace() -> None:
    s = Scenario().run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.6, pinch=("index", 1.0, 1.0)).gap(0.6)
    seq = names(run_recognizer(s.frames))
    assert "drag_start" in seq
    assert seq.index("drag_cancel") < seq.index("hand_lost")
    assert "drag_end" not in seq


def test_brief_dropout_inside_grace_changes_nothing() -> None:
    s = Scenario().run("point", 0.6).gap(0.1).run("point", 0.6)
    seq = names(run_recognizer(s.frames))
    assert "hand_lost" not in seq and "exit_point" not in seq


def test_three_finger_swipe_right_then_slow_return_is_ignored() -> None:
    s = Scenario().run("three", 0.5, start=(0.35, 0.85))
    s.run("three", 0.25, start=(0.35, 0.85), end=(0.65, 0.85))  # fast flick right
    s.run("three", 0.9, start=(0.65, 0.85), end=(0.35, 0.85))  # slow return
    seq = names(run_recognizer(s.frames))
    assert seq.count("three_swipe_right") == 1
    assert "three_swipe_left" not in seq


def test_fast_return_inside_opposite_cooldown_is_ignored() -> None:
    s = Scenario().run("three", 0.5, start=(0.35, 0.85))
    s.run("three", 0.25, start=(0.35, 0.85), end=(0.65, 0.85))
    s.run("three", 0.25, start=(0.65, 0.85), end=(0.35, 0.85))
    assert "three_swipe_left" not in names(run_recognizer(s.frames))


def test_swipe_left_after_the_cooldown_works() -> None:
    s = Scenario().run("peace", 0.5, start=(0.35, 0.85))
    s.run("peace", 0.25, start=(0.35, 0.85), end=(0.65, 0.85))
    s.run("peace", 1.3, start=(0.65, 0.85))
    s.run("peace", 0.25, start=(0.65, 0.85), end=(0.35, 0.85))
    seq = names(run_recognizer(s.frames))
    assert seq.count("peace_swipe_right") == 1 and seq.count("peace_swipe_left") == 1


def test_slow_drift_is_not_a_swipe() -> None:
    s = Scenario(noise=0.003).run("three", 0.4, start=(0.3, 0.85))
    s.run("three", 3.0, start=(0.3, 0.85), end=(0.7, 0.85))
    assert not [n for n in names(run_recognizer(s.frames)) if "swipe" in n]


def test_exit_event_fires_when_pose_changes() -> None:
    s = Scenario().run("three", 0.5).run("fist", 0.5)
    seq = names(run_recognizer(s.frames))
    assert seq.index("enter_three") < seq.index("exit_three") < seq.index("enter_fist")


def test_two_finger_vertical_motion_scrolls_not_swipes() -> None:
    s = Scenario(noise=0.002).run("peace", 0.5, start=(0.5, 0.85))
    s.run("peace", 1.0, start=(0.5, 0.85), end=(0.5, 0.65))  # hand up 0.2
    ev = run_recognizer(s.frames)
    scroll = [e.value for e in ev if e.name == "scroll"]
    assert scroll and all(v > 0 for v in scroll)
    assert 4 <= sum(scroll) <= 8
    assert not [e for e in ev if "swipe" in e.name]


def test_shaka_down_lowers_volume_and_horns_up_zooms_in() -> None:
    s = (
        Scenario()
        .run("shaka", 0.5, start=(0.5, 0.6))
        .run("shaka", 1.0, start=(0.5, 0.6), end=(0.5, 0.8))
    )
    vol = [e.value for e in run_recognizer(s.frames) if e.name == "volume"]
    assert vol and sum(vol) < 0
    z = (
        Scenario()
        .run("horns", 0.5, start=(0.5, 0.8))
        .run("horns", 1.0, start=(0.5, 0.8), end=(0.5, 0.6))
    )
    zoom = [e.value for e in run_recognizer(z.frames) if e.name == "zoom"]
    assert zoom and sum(zoom) > 0


def test_still_hand_with_jitter_emits_no_axis_events() -> None:
    s = Scenario(noise=0.004).run("peace", 3.0)
    assert not [n for n in names(run_recognizer(s.frames)) if n in ("scroll", "volume", "zoom")]


def test_open_palm_flick_down_is_show_desktop_gesture() -> None:
    s = (
        Scenario()
        .run("open", 0.5, start=(0.5, 0.5))
        .run("open", 0.25, start=(0.5, 0.5), end=(0.5, 0.82))
    )
    assert "open_swipe_down" in names(run_recognizer(s.frames))


def test_fist_never_starts_a_pinch() -> None:
    # A fist has the thumb close to the fingertips; it must not click.
    s = Scenario(noise=0.002).run("fist", 1.5)
    assert not [n for n in names(run_recognizer(s.frames)) if "click" in n or "drag" in n]
