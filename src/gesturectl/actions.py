"""Action mapping: validated action specs from YAML, and the executor that runs them.

The executor translates abstract gesture events into `InputBackend` calls. It holds no gesture
logic (thresholds, poses, timing of gestures) and no OS code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from gesturectl.backends.base import InputBackend, UnsupportedAction
from gesturectl.events import DIRECTIONS, GestureEvent
from gesturectl.keys import normalize_key

log = logging.getLogger(__name__)

BUTTONS = ("left", "right", "middle")
NAV_NAMES = ("back", "home", "recents", "volume_up", "volume_down")

# kind -> (required params, optional params)
_SCHEMA: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "pointer": (frozenset(), frozenset()),
    "click": (frozenset({"button"}), frozenset()),
    "button_down": (frozenset({"button"}), frozenset()),
    "button_up": (frozenset({"button"}), frozenset()),
    "drag_cancel": (frozenset(), frozenset()),
    "scroll": (frozenset(), frozenset({"scale"})),
    "hotkey": (frozenset({"keys"}), frozenset()),
    "hold_hotkey": (frozenset({"hold", "keys"}), frozenset({"timeout_s"})),
    "release_holds": (frozenset(), frozenset()),
    "axis_key": (frozenset({"positive", "negative"}), frozenset()),
    "scroll_modifier": (frozenset({"modifier"}), frozenset({"scale"})),
    "tap": (frozenset(), frozenset()),
    "swipe": (frozenset({"direction"}), frozenset({"distance", "duration_ms"})),
    "nav": (frozenset({"name"}), frozenset()),
    "axis_nav": (frozenset({"positive", "negative"}), frozenset()),
    "axis_swipe": (frozenset({"positive", "negative"}), frozenset({"distance", "duration_ms"})),
    "noop": (frozenset(), frozenset()),
}


class ActionError(ValueError):
    """Raised for an invalid action spec."""


@dataclass(frozen=True)
class Action:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


def _number(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ActionError(f"{where}: expected a number, got {v!r}")
    return float(v)


def _key_list(v: Any, where: str) -> list[str]:
    if not isinstance(v, list) or not v:
        raise ActionError(f"{where}: expected a non-empty list of key names")
    try:
        return [normalize_key(str(k)) for k in v]
    except ValueError as exc:
        raise ActionError(f"{where}: {exc}") from exc


def _one_of(v: Any, allowed: tuple[str, ...], where: str) -> str:
    if v not in allowed:
        raise ActionError(f"{where}: {v!r} is not one of {list(allowed)}")
    return str(v)


def parse_action(spec: Any, where: str) -> Action:
    """Validate one YAML binding such as ``{action: hotkey, keys: [ctrl, tab]}``."""
    if not isinstance(spec, dict) or "action" not in spec:
        raise ActionError(f"{where}: expected a mapping with an 'action' key")
    kind = spec["action"]
    if kind not in _SCHEMA:
        raise ActionError(f"{where}: unknown action {kind!r}; choose from {sorted(_SCHEMA)}")
    required, optional = _SCHEMA[kind]
    params = {k: v for k, v in spec.items() if k != "action"}
    unknown = set(params) - required - optional
    if unknown:
        raise ActionError(f"{where}: unknown parameter(s) {sorted(unknown)} for {kind!r}")
    missing = required - set(params)
    if missing:
        raise ActionError(f"{where}: missing parameter(s) {sorted(missing)} for {kind!r}")

    clean: dict[str, Any] = {}
    for key, value in params.items():
        w = f"{where}.{key}"
        if key == "button":
            clean[key] = _one_of(value, BUTTONS, w)
        elif key in ("keys", "hold"):
            clean[key] = _key_list(value, w)
        elif key == "modifier":
            clean[key] = _key_list([value], w)[0]
        elif key in ("positive", "negative"):
            if kind == "axis_key":
                clean[key] = _key_list([value], w)[0]
            elif kind == "axis_nav":
                clean[key] = _one_of(value, NAV_NAMES, w)
            else:  # axis_swipe
                clean[key] = _one_of(value, DIRECTIONS, w)
        elif key == "direction":
            clean[key] = _one_of(value, DIRECTIONS, w)
        elif key == "name":
            clean[key] = _one_of(value, NAV_NAMES, w)
        else:  # scale, timeout_s, distance, duration_ms
            clean[key] = _number(value, w)
    return Action(kind, clean)


class Executor:
    """Runs bound actions for gesture events against an `InputBackend`."""

    # Keep the cursor off the very edge: pyautogui's fail-safe treats a screen corner as
    # "abort", and pointing into a corner must not trip it. Only a physical mouse can.
    EDGE_MARGIN = 2

    def __init__(self, backend: InputBackend, bindings: dict[str, Action]) -> None:
        self._backend = backend
        self._bindings = bindings
        self._screen = backend.screen_size()
        self._last_px: tuple[int, int] | None = None
        self._held_keys: list[str] = []
        self._hold_deadline = 0.0
        self._warned: set[str] = set()

    # -- public ---------------------------------------------------------------------------
    def handle(self, ev: GestureEvent) -> None:
        action = self._bindings.get(ev.name)
        if action is None:
            return
        try:
            getattr(self, f"_do_{action.kind}")(action.params, ev)
        except UnsupportedAction as exc:
            if action.kind not in self._warned:
                self._warned.add(action.kind)
                log.warning("backend cannot run %r (%s); ignoring", action.kind, exc)

    def tick(self, t: float) -> None:
        """Release held modifier keys (e.g. Alt of Alt+Tab) once the hold has timed out."""
        if self._held_keys and t >= self._hold_deadline:
            self._release_holds()

    def release_all(self) -> None:
        self._release_holds()
        self._backend.release_all()
        self._last_px = None

    # -- helpers --------------------------------------------------------------------------
    def _to_px(self, pos: tuple[float, float]) -> tuple[int, int]:
        w, h = self._screen
        m = self.EDGE_MARGIN
        x = min(max(round(pos[0] * (w - 1)), m), w - 1 - m)
        y = min(max(round(pos[1] * (h - 1)), m), h - 1 - m)
        return x, y

    def _move_to(self, pos: tuple[float, float] | None) -> None:
        if pos is None:
            return
        px = self._to_px(pos)
        if px != self._last_px:
            self._backend.move_pointer(*px)
            self._last_px = px

    def _press(self, keys: list[str]) -> None:
        for k in keys:
            self._backend.key_down(k)
        for k in reversed(keys):
            self._backend.key_up(k)

    def _release_holds(self) -> None:
        for k in reversed(self._held_keys):
            self._backend.key_up(k)
        self._held_keys.clear()

    # -- actions --------------------------------------------------------------------------
    def _do_noop(self, p: dict[str, Any], ev: GestureEvent) -> None:
        return

    def _do_pointer(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._move_to(ev.pos)

    def _do_click(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._move_to(ev.pos)
        self._backend.click(p["button"])

    def _do_button_down(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._move_to(ev.pos)
        self._backend.button_down(p["button"])

    def _do_button_up(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._move_to(ev.pos)
        self._backend.button_up(p["button"])

    def _do_drag_cancel(self, p: dict[str, Any], ev: GestureEvent) -> None:
        # Escape while the button is still down cancels an OS drag-and-drop; then release.
        self._press(["esc"])
        self._backend.button_up("left")

    def _do_scroll(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._backend.scroll(0, round(ev.value * p.get("scale", 1.0)))

    def _do_hotkey(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._press(p["keys"])

    def _do_hold_hotkey(self, p: dict[str, Any], ev: GestureEvent) -> None:
        for k in p["hold"]:
            if k not in self._held_keys:
                self._backend.key_down(k)
                self._held_keys.append(k)
        self._press(p["keys"])
        self._hold_deadline = ev.t + p.get("timeout_s", 1.5)

    def _do_release_holds(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._release_holds()

    def _do_axis_key(self, p: dict[str, Any], ev: GestureEvent) -> None:
        key = p["positive"] if ev.value > 0 else p["negative"]
        for _ in range(abs(round(ev.value))):
            self._press([key])

    def _do_scroll_modifier(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._backend.key_down(p["modifier"])
        try:
            self._backend.scroll(0, round(ev.value * p.get("scale", 1.0)))
        finally:
            self._backend.key_up(p["modifier"])

    def _do_tap(self, p: dict[str, Any], ev: GestureEvent) -> None:
        if ev.pos is None:
            return
        x, y = self._to_px(ev.pos)
        self._backend.tap(x, y)

    def _swipe(self, direction: str, distance: float, duration_ms: float) -> None:
        w, h = self._screen
        cx, cy = w // 2, h // 2
        dx = {"left": -1, "right": 1}.get(direction, 0) * distance * w / 2
        dy = {"up": -1, "down": 1}.get(direction, 0) * distance * h / 2
        self._backend.swipe(
            round(cx - dx), round(cy - dy), round(cx + dx), round(cy + dy), round(duration_ms)
        )

    def _do_swipe(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._swipe(p["direction"], p.get("distance", 0.5), p.get("duration_ms", 250))

    def _do_nav(self, p: dict[str, Any], ev: GestureEvent) -> None:
        self._backend.nav(p["name"])

    def _do_axis_nav(self, p: dict[str, Any], ev: GestureEvent) -> None:
        name = p["positive"] if ev.value > 0 else p["negative"]
        for _ in range(abs(round(ev.value))):
            self._backend.nav(name)

    def _do_axis_swipe(self, p: dict[str, Any], ev: GestureEvent) -> None:
        direction = p["positive"] if ev.value > 0 else p["negative"]
        self._swipe(direction, p.get("distance", 0.3), p.get("duration_ms", 200))
