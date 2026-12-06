"""Android backend over ADB (`adb shell input ...`). No gesture logic here.

Each ADB call costs roughly 50-150 ms, so calls run on a single worker thread and never
block the camera loop. Arguments are passed as a list (no shell on the PC) and every value
interpolated into the on-device command is an integer or a name from a fixed table.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from gesturectl.backends.base import InputBackend

log = logging.getLogger(__name__)

_SERIAL = re.compile(r"^[A-Za-z0-9._:\-]{1,64}$")
_SIZE = re.compile(r"(?:Override|Physical) size:\s*(\d+)x(\d+)")

# nav name -> Android KEYCODE constant (fixed table: nothing user-supplied reaches the shell)
_KEYCODES = {
    "back": "KEYCODE_BACK",
    "home": "KEYCODE_HOME",
    "recents": "KEYCODE_APP_SWITCH",
    "volume_up": "KEYCODE_VOLUME_UP",
    "volume_down": "KEYCODE_VOLUME_DOWN",
}

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class AdbError(RuntimeError):
    pass


class AdbBackend(InputBackend):
    def __init__(
        self,
        adb_path: str = "adb",
        serial: str | None = None,
        runner: Runner | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        if serial is not None and not _SERIAL.match(serial):
            raise ValueError(f"invalid device serial {serial!r}")
        self._base: list[str] = [adb_path] + (["-s", serial] if serial else [])
        self._run: Runner = runner or subprocess.run
        self._timeout = timeout_s
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adb")
        self._size: tuple[int, int] | None = None

    # -- low level ------------------------------------------------------------------------
    def _exec(self, args: Sequence[str]) -> str:
        cmd = [*self._base, *args]
        try:
            proc: Any = self._run(
                cmd, capture_output=True, text=True, timeout=self._timeout, check=False
            )
        except FileNotFoundError as exc:
            raise AdbError(f"adb not found ({self._base[0]!r}); install platform-tools") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb timed out: {' '.join(cmd)}") from exc
        if proc.returncode != 0:
            raise AdbError(f"adb failed ({proc.returncode}): {(proc.stderr or '').strip()}")
        return str(proc.stdout)

    def _submit(self, args: Sequence[str]) -> None:
        def job() -> None:
            try:
                self._exec(args)
            except AdbError:
                log.exception("adb command failed")

        self._pool.submit(job)

    def check_device(self) -> None:
        """Fail early with a clear message when no authorised device is attached."""
        state = self._exec(["get-state"]).strip()
        if state != "device":
            raise AdbError(f"device state is {state!r}, expected 'device'")

    # -- InputBackend ---------------------------------------------------------------------
    def screen_size(self) -> tuple[int, int]:
        if self._size is None:
            out = self._exec(["shell", "wm", "size"])
            matches = _SIZE.findall(out)
            if not matches:
                raise AdbError(f"could not parse screen size from {out!r}")
            w, h = matches[-1]  # an "Override size" line, when present, comes last and wins
            self._size = (int(w), int(h))
        return self._size

    def tap(self, x: int, y: int) -> None:
        self._submit(["shell", "input", "tap", str(int(x)), str(int(y))])

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        coords = [str(int(v)) for v in (x1, y1, x2, y2, max(duration_ms, 1))]
        self._submit(["shell", "input", "swipe", *coords])

    def nav(self, name: str) -> None:
        if name not in _KEYCODES:
            raise ValueError(f"unknown nav key {name!r}")
        self._submit(["shell", "input", "keyevent", _KEYCODES[name]])

    def release_all(self) -> None:
        pass  # `adb shell input` commands are atomic; nothing can be left held

    def close(self) -> None:
        self._pool.shutdown(wait=True)
