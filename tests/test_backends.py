from __future__ import annotations

import subprocess
from typing import Any

import pytest

from gesturectl.backends.android_adb import AdbBackend, AdbError
from gesturectl.backends.base import FailSafeTriggered, UnsupportedAction
from gesturectl.backends.windows import WindowsBackend


class FakePyAutoGUI:
    """Stands in for pyautogui so the backend is testable on any OS, without a display."""

    class FailSafeException(Exception):
        pass

    def __init__(self) -> None:
        self.FAILSAFE = False
        self.PAUSE = 1.0
        self.MINIMUM_DURATION = 1.0
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.raise_on: set[str] = set()
        self.failsafe_during_release: list[bool] = []

    def size(self) -> tuple[int, int]:
        return (1920, 1080)

    def _do(self, name: str, *a: Any, **kw: Any) -> None:
        if name in self.raise_on and self.FAILSAFE:
            raise self.FailSafeException("corner")
        if name in ("keyUp", "mouseUp"):
            self.failsafe_during_release.append(self.FAILSAFE)
        self.calls.append((name, a, kw))

    def __getattr__(self, name: str) -> Any:
        if name in (
            "moveTo",
            "mouseDown",
            "mouseUp",
            "click",
            "scroll",
            "hscroll",
            "keyDown",
            "keyUp",
        ):
            return lambda *a, **kw: self._do(name, *a, **kw)
        raise AttributeError(name)


def test_windows_backend_sets_safety_and_speed_options() -> None:
    pg = FakePyAutoGUI()
    WindowsBackend(pg)
    assert pg.FAILSAFE is True and pg.PAUSE == 0 and pg.MINIMUM_DURATION == 0


def test_windows_backend_maps_calls_and_never_pauses() -> None:
    pg = FakePyAutoGUI()
    b = WindowsBackend(pg)
    b.move_pointer(10, 20)
    b.click("right")
    b.scroll(0, 3)
    b.key_down("win")
    b.key_up("win")
    assert b.screen_size() == (1920, 1080)
    names = [c[0] for c in pg.calls]
    assert names == ["moveTo", "click", "scroll", "keyDown", "keyUp"]
    assert pg.calls[3][1] == ("winleft",)
    assert all(c[2].get("_pause") is False for c in pg.calls)


def test_windows_release_all_releases_in_reverse_and_clears_state() -> None:
    pg = FakePyAutoGUI()
    b = WindowsBackend(pg)
    b.key_down("alt")
    b.key_down("shift")
    b.button_down("left")
    pg.calls.clear()
    b.release_all()
    assert [(c[0], c[1]) for c in pg.calls] == [
        ("keyUp", ("shift",)),
        ("keyUp", ("alt",)),
        ("mouseUp", ()),
    ]
    pg.calls.clear()
    b.release_all()
    assert pg.calls == []  # idempotent


def test_failsafe_is_translated_but_release_still_happens() -> None:
    pg = FakePyAutoGUI()
    b = WindowsBackend(pg)
    b.key_down("alt")
    pg.raise_on = {"moveTo", "keyUp", "mouseUp"}  # the physical mouse sits in a corner
    with pytest.raises(FailSafeTriggered):
        b.move_pointer(5, 5)
    b.release_all()  # must NOT raise and must actually release Alt
    assert ("keyUp", ("alt",), {"_pause": False}) in pg.calls
    assert pg.failsafe_during_release[-1] is False  # fail-safe was bypassed for the release
    assert pg.FAILSAFE is True  # ...and restored afterwards


def test_windows_backend_has_no_android_actions() -> None:
    b = WindowsBackend(FakePyAutoGUI())
    with pytest.raises(UnsupportedAction):
        b.tap(1, 1)


class FakeRunner:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.proc = subprocess.CompletedProcess([], returncode, stdout, stderr)

    def __call__(self, cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        self.kwargs.append(kw)
        return self.proc


def test_adb_commands_are_argument_lists_with_integers() -> None:
    r = FakeRunner()
    b = AdbBackend(serial="emulator-5554", runner=r)
    b.tap(100, 200)
    b.swipe(1, 2, 3, 4, 250)
    b.nav("home")
    b.nav("recents")
    b.close()  # waits for the worker
    assert r.calls == [
        ["adb", "-s", "emulator-5554", "shell", "input", "tap", "100", "200"],
        ["adb", "-s", "emulator-5554", "shell", "input", "swipe", "1", "2", "3", "4", "250"],
        ["adb", "-s", "emulator-5554", "shell", "input", "keyevent", "KEYCODE_HOME"],
        ["adb", "-s", "emulator-5554", "shell", "input", "keyevent", "KEYCODE_APP_SWITCH"],
    ]
    assert all(kw.get("timeout") for kw in r.kwargs)
    assert "shell" not in [kw.get("shell") for kw in r.kwargs]  # never shell=True on the PC


@pytest.mark.parametrize("serial", ["a; rm -rf /", "x y", "", "a" * 65, "$(id)"])
def test_adb_rejects_unsafe_serials(serial: str) -> None:
    with pytest.raises(ValueError):
        AdbBackend(serial=serial, runner=FakeRunner())


def test_adb_rejects_unknown_nav() -> None:
    with pytest.raises(ValueError):
        AdbBackend(runner=FakeRunner()).nav("power; reboot")


def test_adb_screen_size_prefers_override() -> None:
    out = "Physical size: 1080x2400\nOverride size: 720x1600\n"
    assert AdbBackend(runner=FakeRunner(out)).screen_size() == (720, 1600)
    assert AdbBackend(runner=FakeRunner("Physical size: 1080x2400\n")).screen_size() == (1080, 2400)


def test_adb_errors_are_clear() -> None:
    with pytest.raises(AdbError, match="could not parse"):
        AdbBackend(runner=FakeRunner("garbage")).screen_size()
    with pytest.raises(AdbError, match="device state"):
        AdbBackend(runner=FakeRunner("unauthorized\n")).check_device()
    with pytest.raises(AdbError, match="adb failed"):
        AdbBackend(runner=FakeRunner(returncode=1, stderr="no devices")).check_device()

    def missing(cmd: list[str], **kw: Any) -> Any:
        raise FileNotFoundError

    with pytest.raises(AdbError, match="not found"):
        AdbBackend(runner=missing).check_device()


def test_adb_failure_in_worker_does_not_crash_the_loop(caplog: pytest.LogCaptureFixture) -> None:
    b = AdbBackend(runner=FakeRunner(returncode=1, stderr="device offline"))
    b.tap(1, 1)
    b.close()  # joins the worker; must not raise
    assert "adb command failed" in caplog.text


def test_adb_has_no_keyboard_or_pointer() -> None:
    b = AdbBackend(runner=FakeRunner())
    with pytest.raises(UnsupportedAction):
        b.key_down("ctrl")
    with pytest.raises(UnsupportedAction):
        b.move_pointer(1, 1)
