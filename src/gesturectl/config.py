"""Strictly validated YAML configuration.

A packaged default profile is always loaded first and the user's file is deep-merged over it.
Unknown keys, unknown event names, unknown key names and bad numbers all raise `ConfigError`
at load time, never when a gesture fires.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import yaml

from gesturectl.actions import Action, ActionError, parse_action
from gesturectl.events import known_event_names
from gesturectl.gestures.poses import NAMED_POSES
from gesturectl.keys import MODIFIERS, normalize_key

T = TypeVar("T")

PROFILES = ("windows", "android")


class ConfigError(ValueError):
    """Raised for any invalid configuration."""


@dataclass
class SafetyCfg:
    kill_switch: str = "ctrl+alt+q"
    min_confidence: float = 0.6
    hand: str = "Right"  # Right | Left | Any (as seen by the user)
    hand_lost_grace_s: float = 0.3
    engage_hold_s: float = 1.0
    disengage_hold_s: float = 1.0
    start_engaged: bool = False


@dataclass
class SmoothingCfg:
    min_cutoff: float = 1.5
    beta: float = 15.0
    d_cutoff: float = 1.0


@dataclass
class PointerCfg:
    # Active region of the camera frame (x0, y0, x1, y1) mapped onto the whole screen.
    box: list[float] = field(default_factory=lambda: [0.2, 0.15, 0.8, 0.7])
    smoothing: SmoothingCfg = field(default_factory=SmoothingCfg)
    anchor_lookback_s: float = 0.2


@dataclass
class PoseCfg:
    extend_ratio: float = 1.15
    thumb_spread: float = 0.6
    hold_s: float = 0.15


@dataclass
class PinchCfg:
    close_below: float = 0.28
    open_above: float = 0.45
    confirm_s: float = 0.04
    release_s: float = 0.06
    drag_hold_s: float = 0.35


@dataclass
class SwipeCfg:
    window_s: float = 0.4
    min_disp: float = 0.15
    min_speed: float = 0.7
    dominance: float = 2.0
    cooldown_s: float = 0.5
    opposite_cooldown_s: float = 1.0
    palm_smoothing: SmoothingCfg = field(
        default_factory=lambda: SmoothingCfg(min_cutoff=2.0, beta=5.0)
    )
    # Which swipe directions each pose may emit.
    directions: dict[str, list[str]] = field(
        default_factory=lambda: {
            "peace": ["left", "right"],
            "three": ["left", "right"],
            "open": ["left", "right", "up", "down"],
        }
    )


@dataclass
class AxisCfg:
    scroll_step: float = 0.03
    volume_step: float = 0.04
    zoom_step: float = 0.05


@dataclass
class Config:
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    pointer: PointerCfg = field(default_factory=PointerCfg)
    pose: PoseCfg = field(default_factory=PoseCfg)
    pinch: PinchCfg = field(default_factory=PinchCfg)
    swipe: SwipeCfg = field(default_factory=SwipeCfg)
    axis: AxisCfg = field(default_factory=AxisCfg)
    bindings: dict[str, Action] = field(default_factory=dict)


def _coerce(v: Any, ty: Any, path: str) -> Any:
    origin = get_origin(ty)
    ok = False
    if ty is bool:
        ok = isinstance(v, bool)
    elif ty is int:
        ok = isinstance(v, int) and not isinstance(v, bool)
    elif ty is float:
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        if ok:
            return float(v)
    elif ty is str:
        ok = isinstance(v, str)
    elif origin is list:
        if not isinstance(v, list):
            raise ConfigError(f"{path}: expected a list")
        (item,) = get_args(ty)
        return [_coerce(x, item, f"{path}[{i}]") for i, x in enumerate(v)]
    elif origin is dict:
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: expected a mapping")
        kt, vt = get_args(ty)
        return {_coerce(k, kt, path): _coerce(x, vt, f"{path}.{k}") for k, x in v.items()}
    else:
        raise ConfigError(f"{path}: unsupported type {ty!r}")
    if not ok:
        raise ConfigError(f"{path}: expected {getattr(ty, '__name__', ty)}, got {v!r}")
    return v


def _build(cls: type[T], data: Any, path: str) -> T:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}; valid: {sorted(names)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        ty = hints[name]
        if isinstance(ty, type) and is_dataclass(ty):
            kwargs[name] = _build(ty, value, f"{path}.{name}")
        else:
            kwargs[name] = _coerce(value, ty, f"{path}.{name}")
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        elif value is None and key in out:
            del out[key]  # `key: null` removes a default (used to unbind an event)
        else:
            out[key] = value
    return out


def _merge_layer(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge settings, but replace each binding wholesale.

    Merging inside a binding would let a stale parameter (e.g. `button`) leak into a binding
    the user switched to a different action.
    """
    over = dict(over)
    over_bindings = over.pop("bindings", None) or {}
    base = dict(base)
    bindings = dict(base.pop("bindings", None) or {})
    for event, spec in over_bindings.items():
        if spec is None:
            bindings.pop(event, None)
        else:
            bindings[event] = spec
    merged = _deep_merge(base, over)
    merged["bindings"] = bindings
    return merged


def parse_hotkey(spec: str) -> list[str]:
    """Split ``ctrl+alt+q`` into normalised parts; require at least one modifier."""
    try:
        parts = [normalize_key(p) for p in spec.split("+")]
    except ValueError as exc:
        raise ConfigError(f"safety.kill_switch: {exc}") from exc
    if len(parts) < 2 or not any(p in MODIFIERS for p in parts[:-1]) or parts[-1] in MODIFIERS:
        raise ConfigError("safety.kill_switch: needs at least one modifier plus a final key")
    return parts


def _validate(cfg: Config) -> None:
    s, p, pi, sw, ax = cfg.safety, cfg.pointer, cfg.pinch, cfg.swipe, cfg.axis
    if s.hand not in ("Right", "Left", "Any"):
        raise ConfigError("safety.hand: must be Right, Left or Any")
    if not 0.0 <= s.min_confidence <= 1.0:
        raise ConfigError("safety.min_confidence: must be within 0..1")
    for name in ("hand_lost_grace_s", "engage_hold_s", "disengage_hold_s"):
        if getattr(s, name) <= 0:
            raise ConfigError(f"safety.{name}: must be positive")
    parse_hotkey(s.kill_switch)
    if len(p.box) != 4:
        raise ConfigError("pointer.box: needs 4 numbers [x0, y0, x1, y1]")
    x0, y0, x1, y1 = p.box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ConfigError("pointer.box: must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    if not 0 < pi.close_below < pi.open_above:
        raise ConfigError("pinch: need 0 < close_below < open_above (hysteresis)")
    if pi.drag_hold_s <= 0:
        raise ConfigError("pinch.drag_hold_s: must be positive")
    for label, cut in (
        ("pointer.smoothing", p.smoothing),
        ("swipe.palm_smoothing", sw.palm_smoothing),
    ):
        if cut.min_cutoff <= 0 or cut.d_cutoff <= 0 or cut.beta < 0:
            raise ConfigError(f"{label}: cutoffs must be positive and beta >= 0")
    if min(ax.scroll_step, ax.volume_step, ax.zoom_step) <= 0:
        raise ConfigError("axis: step sizes must be positive")
    if sw.min_disp <= 0 or sw.min_speed <= 0 or sw.window_s <= 0 or sw.dominance < 1:
        raise ConfigError("swipe: min_disp, min_speed, window_s must be positive; dominance >= 1")
    poses = {pose.value for pose in NAMED_POSES}
    for pose, dirs in sw.directions.items():
        if pose not in poses:
            raise ConfigError(f"swipe.directions: unknown pose {pose!r}")
        bad = set(dirs) - {"left", "right", "up", "down"}
        if bad:
            raise ConfigError(f"swipe.directions.{pose}: unknown direction(s) {sorted(bad)}")


def _read_yaml(text: str, origin: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{origin}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{origin}: top level must be a mapping")
    return data


def default_profile_text(profile: str) -> str:
    if profile not in PROFILES:
        raise ConfigError(f"unknown profile {profile!r}; choose from {list(PROFILES)}")
    return resources.files("gesturectl").joinpath(f"profiles/{profile}.yaml").read_text("utf-8")


def load_config(
    path: Path | None = None,
    profile: str = "windows",
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Load the packaged profile, then deep-merge the optional user file and overrides."""
    data = _read_yaml(default_profile_text(profile), f"<packaged {profile}.yaml>")
    if path is not None:
        data = _merge_layer(data, _read_yaml(path.read_text("utf-8"), str(path)))
    if overrides:
        data = _merge_layer(data, overrides)
    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> Config:
    data = dict(data)
    raw_bindings = data.pop("bindings", None) or {}
    if not isinstance(raw_bindings, dict):
        raise ConfigError("bindings: expected a mapping of event name -> action")
    cfg = _build(Config, data, "config")
    known = known_event_names()
    for event, spec in raw_bindings.items():
        if event not in known:
            raise ConfigError(f"bindings: unknown event {event!r}")
        try:
            cfg.bindings[event] = parse_action(spec, f"bindings.{event}")
        except ActionError as exc:
            raise ConfigError(str(exc)) from exc
    _validate(cfg)
    return cfg
