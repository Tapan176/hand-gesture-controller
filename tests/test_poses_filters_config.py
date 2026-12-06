from __future__ import annotations

import random
from pathlib import Path

import pytest

from conftest import make_cfg
from gesturectl.config import ConfigError, load_config, parse_hotkey
from gesturectl.filters import OneEuro
from gesturectl.gestures.poses import Pose, classify, extension, pinch_ratio
from gesturectl.keys import normalize_key
from gesturectl.landmarks import Hand
from synth import POSES, local_hand


def _hand(pose: str, **kw: object) -> Hand:
    return Hand(local_hand(pose, **kw) * 0.18 + [0.5, 0.8, 0.0])  # type: ignore[arg-type]


@pytest.mark.parametrize("pose", sorted(POSES))
def test_synthetic_poses_classify(pose: str) -> None:
    cfg = load_config()
    got = classify(extension(_hand(pose), cfg.pose.extend_ratio, cfg.pose.thumb_spread))
    assert got == Pose(pose)


def test_pose_is_rotation_invariant() -> None:
    import numpy as np

    cfg = load_config()
    pts = local_hand("peace")
    theta = np.deg2rad(70)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts[:, :2] = pts[:, :2] @ rot.T
    hand = Hand(pts * 0.18 + [0.5, 0.5, 0.0])
    assert classify(extension(hand, cfg.pose.extend_ratio, cfg.pose.thumb_spread)) == Pose.PEACE


def test_pinch_ratio_small_when_touching_large_when_open() -> None:
    assert pinch_ratio(_hand("point", pinch=("index", 1.0)), "index") < 0.2
    assert pinch_ratio(_hand("point"), "index") > 0.9


def test_one_euro_reduces_jitter_when_still() -> None:
    rng = random.Random(1)
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    raw = [0.5 + rng.gauss(0, 0.01) for _ in range(120)]
    out = [f(x, i / 30) for i, x in enumerate(raw)]

    def spread(v: list[float]) -> float:
        m = sum(v) / len(v)
        return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5

    assert spread(out[30:]) < 0.5 * spread(raw[30:])


def test_one_euro_beta_cuts_lag_on_fast_motion() -> None:
    slow, fast = OneEuro(1.0, 0.0), OneEuro(1.0, 20.0)
    for i in range(31):
        x = i / 30.0  # 1 unit/s ramp
        s, q = slow(x, i / 30), fast(x, i / 30)
    assert abs(q - x) < abs(s - x)


def test_one_euro_rejects_bad_cutoff() -> None:
    with pytest.raises(ValueError):
        OneEuro(min_cutoff=0)


def test_default_profiles_load() -> None:
    assert "click_left" in load_config(profile="windows").bindings
    assert "click_left" in load_config(profile="android").bindings


def test_user_file_merges_and_null_unbinds(tmp_path: Path) -> None:
    f = tmp_path / "mine.yaml"
    f.write_text("pinch: {drag_hold_s: 0.5}\nbindings:\n  click_right: null\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.pinch.drag_hold_s == 0.5
    assert "click_right" not in cfg.bindings
    assert "click_left" in cfg.bindings


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"pinchh": {}}, "unknown key"),
        ({"pinch": {"close_below": 0.5, "open_above": 0.4}}, "hysteresis"),
        ({"pinch": {"close_below": "high"}}, "expected float"),
        ({"pinch": {"close_below": True}}, "expected float"),
        ({"safety": {"hand": "Both"}}, "Right, Left or Any"),
        ({"safety": {"kill_switch": "q"}}, "modifier"),
        ({"safety": {"kill_switch": "ctrl+banana"}}, "unknown key"),
        ({"pointer": {"box": [0.9, 0.1, 0.1, 0.7]}}, "pointer.box"),
        ({"bindings": {"click_lefft": {"action": "noop"}}}, "unknown event"),
        ({"bindings": {"click_left": {"action": "explode"}}}, "unknown action"),
        ({"bindings": {"enter_fist": {"action": "click"}}}, "missing"),
        (
            {"bindings": {"click_left": {"action": "click", "button": "left", "x": 1}}},
            "unknown param",
        ),
        (
            {"bindings": {"enter_fist": {"action": "hotkey", "keys": ["ctrl", "tabb"]}}},
            "unknown key",
        ),
        ({"swipe": {"directions": {"wave": ["left"]}}}, "unknown pose"),
        ({"swipe": {"directions": {"peace": ["sideways"]}}}, "unknown direction"),
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object], fragment: str) -> None:
    with pytest.raises(ConfigError, match=fragment):
        make_cfg(**overrides)


def test_malformed_yaml_is_a_config_error(tmp_path: Path) -> None:
    f = tmp_path / "bad.yaml"
    f.write_text("safety: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(f)


def test_key_aliases_and_hotkey_parse() -> None:
    assert normalize_key("Control") == "ctrl"
    assert parse_hotkey("Ctrl+Alt+Q") == ["ctrl", "alt", "q"]
    with pytest.raises(ValueError):
        normalize_key("hyperspace")


def test_replacing_a_binding_does_not_inherit_old_parameters() -> None:
    cfg = make_cfg(bindings={"click_left": {"action": "hotkey", "keys": ["ctrl", "c"]}})
    assert cfg.bindings["click_left"].params == {"keys": ["ctrl", "c"]}


def test_yaml_boolean_keys_are_rejected_not_silently_dropped(tmp_path: Path) -> None:
    # YAML 1.1 reads bare `on`/`off` keys as booleans; that must be a loud error.
    f = tmp_path / "bad.yaml"
    f.write_text("pinch:\n  on: 0.3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(f)
