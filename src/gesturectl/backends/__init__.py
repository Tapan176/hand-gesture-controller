"""Input backends. Import concrete backends lazily; OS libraries are optional extras."""

from gesturectl.backends.base import FailSafeTriggered, InputBackend, UnsupportedAction
from gesturectl.backends.dryrun import DryRunBackend

__all__ = ["DryRunBackend", "FailSafeTriggered", "InputBackend", "UnsupportedAction"]
