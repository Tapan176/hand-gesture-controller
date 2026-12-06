"""The closed vocabulary of key names that config files may use.

Rejecting unknown names at load time means a typo in YAML fails loudly instead of sending a
surprise keystroke.
"""

from __future__ import annotations

import re

MODIFIERS = frozenset({"ctrl", "alt", "shift", "win"})

_ALIASES = {
    "control": "ctrl",
    "escape": "esc",
    "return": "enter",
    "windows": "win",
    "super": "win",
    "cmd": "win",
    "del": "delete",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "page_up": "pageup",
    "page_down": "pagedown",
}

_NAMED = frozenset(
    {
        "tab",
        "esc",
        "enter",
        "space",
        "backspace",
        "delete",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "volume_up",
        "volume_down",
        "volume_mute",
        "media_play_pause",
        "plus",
        "minus",
    }
)

_PATTERN = re.compile(r"^([a-z0-9]|f([1-9]|1[0-9]|2[0-4]))$")


def normalize_key(name: str) -> str:
    """Return the canonical key name or raise ValueError."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key in MODIFIERS or key in _NAMED or _PATTERN.match(key):
        return key
    raise ValueError(f"unknown key name {name!r}")
