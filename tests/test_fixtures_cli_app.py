from __future__ import annotations

import importlib.util
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import make_cfg, names, run_pipeline
from gesturectl import cli
from gesturectl.app import App
from gesturectl.backends.base import FailSafeTriggered, InputBackend
from gesturectl.backends.dryrun import DryRunBackend
from gesturectl.killswitch import to_pynput_hotkey
from gesturectl.landmarks import Hand, load_sequence, save_sequence
from gesturectl.pipeline import Pipeline
from synth import Scenario, local_hand

FIXTURES = Path(__file__).parent / "fixtures"

EXPECTED: dict[str, list[str]] = {
    "click": ["click_left"],
    "right_click": ["click_right"],
    "drag_drop": ["drag_start", "drag_end"],
    "hand_lost_mid_drag": ["drag_start", "drag_cancel", "hand_lost"],
    "alt_tab": ["three_swipe_right", "exit_three"],
    "tab_switch": ["peace_swipe_right", "peace_swipe_left"],
    "scroll_up": ["scroll"],
    "volume_down": ["volume"],
    "low_confidence": [],
}
FORBIDDEN: dict[str, list[str]] = {
    "click": ["drag_start", "click_right"],
    "drag_drop": ["click_left"],
    "alt_tab": ["three_swipe_left"],
    "scroll_up": ["peace_swipe_left", "peace_swipe_right"],
    "low_confidence": ["pointer_move", "enter_point"],
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_recorded_sequence_produces_the_expected_gesture_events(name: str) -> None:
    frames = load_sequence(FIXTURES / f"{name}.json")
    pipe, backend, events = run_pipeline(frames)
    seen = [n for n in names(events) if n not in ("pointer_move", "enter_point", "exit_point")]
    wanted = [n for n in EXPECTED[name]]
    # wanted events appear, in order (other events such as enter_* may interleave)
    it = iter(seen)
    assert all(any(w == s for s in it) for w in wanted), (name, seen)
    for bad in FORBIDDEN.get(name, []):
        assert bad not in names(events), (name, bad)
    pipe.shutdown()
    assert backend.held_keys == set() and backend.held_buttons == set()


def test_fixture_files_are_small_json_and_tracked() -> None:
    files = sorted(FIXTURES.glob("*.json"))
    assert {f.stem for f in files} == set(EXPECTED)
    assert sum(f.stat().st_size for f in files) < 1_000_000


def test_sequence_roundtrip(tmp_path: Path) -> None:
    pts = local_hand("peace") * 0.2 + [0.5, 0.5, 0.0]
    frames = [(0.0, Hand(pts, 0.9, "Right", 1.5)), (0.033, None)]
    path = tmp_path / "seq.json"
    save_sequence(path, frames, aspect=1.5)
    back = load_sequence(path)
    assert back[1][1] is None and back[0][1] is not None
    assert np.allclose(back[0][1].pts, pts, atol=1e-4)  # type: ignore[union-attr]
    assert back[0][1].aspect == 1.5  # type: ignore[union-attr]


def test_sequence_with_wrong_shape_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"version":1,"frames":[{"t":0,"hand":{"score":1,"handedness":"Right","pts":[[0,0,0]]}}]}'
    )
    with pytest.raises(ValueError, match="21x3"):
        load_sequence(bad)


# -- CLI --------------------------------------------------------------------------------------
def test_cli_check_config_lists_bindings(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check-config"]) == 0
    assert "click_left" in capsys.readouterr().out


def test_cli_rejects_bad_config_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "bad.yaml"
    f.write_text("pinch: {close_below: 0.9, open_above: 0.1}\n")
    assert cli.main(["check-config", "--config", str(f)]) == 2
    assert "hysteresis" in capsys.readouterr().err


def test_cli_replay_prints_events(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["replay", str(FIXTURES / "click.json")]) == 0
    assert "click_left" in capsys.readouterr().out


def test_dry_run_is_the_default_even_for_a_real_backend_name() -> None:
    assert isinstance(cli.make_backend("windows", live=False, serial=None), DryRunBackend)
    assert isinstance(cli.make_backend("dryrun", live=True, serial=None), DryRunBackend)
    assert isinstance(cli.make_backend("android", live=False, serial=None), DryRunBackend)


# -- app loop ---------------------------------------------------------------------------------
class FakeTracker:
    def __init__(self, hands: list[Hand | None]) -> None:
        self._hands = iter(hands)

    def detect(self, frame_bgr: Any, t: float) -> Hand | None:
        return next(self._hands)


def test_app_records_timings_and_overlay_state() -> None:
    s = Scenario().run("point", 0.5)
    pipe = Pipeline(make_cfg(safety={"start_engaged": True}), DryRunBackend(quiet=True))
    app = App(pipe, FakeTracker([h for _, h in s.frames]), live=False)
    blank = np.zeros((480, 640, 3), np.uint8)
    for t, _ in s.frames:
        app.process(blank, t)
    assert app.stats.total_ms > 0 and app.stats.fps > 0
    assert app.state.pose == "point" and app.state.engaged and not app.state.live


def test_fail_safe_in_the_backend_kills_input_and_releases() -> None:
    class Cornered(DryRunBackend):
        def move_pointer(self, x: int, y: int) -> None:
            raise FailSafeTriggered("corner")

    backend: InputBackend = Cornered(quiet=True)
    pipe = Pipeline(make_cfg(safety={"start_engaged": True}), backend)
    s = Scenario().run("point", 1.0)
    app = App(pipe, FakeTracker([h for _, h in s.frames]), live=True)
    blank = np.zeros((480, 640, 3), np.uint8)
    for t, _ in s.frames:
        app.process(blank, t)  # must not raise
    assert pipe.safety.killed and app.state.killed


def test_overlay_draws_without_error() -> None:
    pytest.importorskip("cv2", exc_type=ImportError)
    from gesturectl.overlay import OverlayState, Stats, draw

    s = Scenario().run("point", 0.1)
    frame = np.zeros((480, 640, 3), np.uint8)
    state = OverlayState(live=False)
    out = draw(frame, s.frames[-1][1], Stats(), state)
    assert out.shape == frame.shape and out.any() and not frame.any()


def test_kill_switch_hotkey_syntax() -> None:
    assert to_pynput_hotkey("ctrl+alt+q") == "<ctrl>+<alt>+q"
    assert to_pynput_hotkey("Ctrl+Shift+F9") == "<ctrl>+<shift>+<f9>"
    assert to_pynput_hotkey("win+esc") == "<cmd>+<esc>"


# -- download script --------------------------------------------------------------------------
def _load_download_script() -> Any:
    path = Path(__file__).parent.parent / "scripts" / "download_weights.py"
    spec = importlib.util.spec_from_file_location("download_weights", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Resp:
    def __init__(self, body: bytes, ctype: str = "application/octet-stream") -> None:
        self._body, self.headers = body, {"Content-Type": ctype}

    def read(self, n: int = -1) -> bytes:
        out, self._body = self._body[:n], self._body[n:]
        return out

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def test_download_refuses_non_https(tmp_path: Path) -> None:
    dl = _load_download_script()
    for url in ("http://example.com/a.pth", "file:///etc/passwd", "ftp://x/y"):
        with pytest.raises(dl.DownloadError, match="https"):
            dl.download(url, tmp_path / "a.pth")


def test_download_verifies_checksum_and_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    dl = _load_download_script()
    body = b"weights" * 1000
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(body))
    dest = tmp_path / "w.pth"
    with pytest.raises(dl.DownloadError, match="sha256 mismatch"):
        dl.download("https://example.com/w.pth", dest, sha256="0" * 64)
    assert not dest.exists() and not (tmp_path / "w.pth.part").exists()
    ok = dl.download("https://example.com/w.pth", dest, sha256=hashlib.sha256(body).hexdigest())
    assert ok.read_bytes() == body


def test_download_rejects_html_pages_and_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dl = _load_download_script()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(b"<html>", "text/html"))
    with pytest.raises(dl.DownloadError, match="web page"):
        dl.download("https://drive.google.com/file/d/x/view", tmp_path / "w.pth")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(b"x" * 100))
    with pytest.raises(dl.DownloadError, match="limit"):
        dl.download("https://example.com/w", tmp_path / "w.pth", max_bytes=10)
    assert list(tmp_path.iterdir()) == []


def test_jester_download_requires_a_url(capsys: pytest.CaptureFixture[str]) -> None:
    dl = _load_download_script()
    with pytest.raises(SystemExit):
        dl.main(["--jester"])
    assert "--url" in capsys.readouterr().err


def test_fps_is_frames_over_time_not_mean_inverse_interval() -> None:
    from gesturectl.overlay import Stats

    st = Stats()
    # Jittery 30 fps: alternating 10 ms and 56.7 ms gaps (mean gap 33.3 ms = 30 fps).
    t = 0.0
    for i in range(60):
        t += 0.01 if i % 2 else 0.0567
        st.update(5.0, 1.0, t)
    assert 28.0 < st.fps < 32.0  # averaging 1/gap would report ~55


def test_cli_rejects_unknown_arguments_but_forwards_benchmark_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["check-config", "--bogus"])
    seen: list[str] = []
    monkeypatch.setattr(cli, "cmd_benchmark_jester", lambda a: seen.extend(a.rest) or 0)
    parser_args = cli.build_parser().parse_known_args(["benchmark-jester", "--iters", "1"])
    assert parser_args[1] == ["--iters", "1"]
