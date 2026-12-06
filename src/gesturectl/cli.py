"""Command line: run, replay, record, check-config, benchmark-jester."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from gesturectl.backends.base import InputBackend
from gesturectl.backends.dryrun import DryRunBackend
from gesturectl.config import PROFILES, Config, ConfigError, load_config
from gesturectl.landmarks import Frame, load_sequence, save_sequence
from gesturectl.pipeline import Pipeline

DEFAULT_MODEL = Path("models/hand_landmarker.task")


def make_backend(name: str, live: bool, serial: str | None) -> InputBackend:
    """Dry-run is the default: real input needs both a real backend name and --live."""
    if not live or name == "dryrun":
        return DryRunBackend(screen=(1080, 2400) if name == "android" else (1920, 1080))
    if name == "windows":
        from gesturectl.backends.windows import WindowsBackend

        return WindowsBackend()
    from gesturectl.backends.android_adb import AdbBackend

    adb = AdbBackend(serial=serial)
    adb.check_device()
    return adb


def _profile(args: argparse.Namespace) -> str:
    return str(args.profile or ("android" if args.backend == "android" else "windows"))


def _load(args: argparse.Namespace) -> Config:
    return load_config(args.config, profile=_profile(args))


def cmd_check_config(args: argparse.Namespace) -> int:
    cfg = _load(args)
    print(f"OK: profile {_profile(args)!r}, {len(cfg.bindings)} bindings")
    for event, action in sorted(cfg.bindings.items()):
        print(f"  {event:<20} -> {action.kind} {action.params or ''}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Run a recorded landmark sequence through the full pipeline in dry-run. No camera."""
    cfg = load_config(
        args.config, profile=_profile(args), overrides={"safety": {"start_engaged": True}}
    )
    frames: list[Frame] = load_sequence(args.sequence)
    logging.getLogger("gesturectl.dryrun").setLevel(logging.INFO)
    backend = DryRunBackend(screen=(1080, 2400) if _profile(args) == "android" else (1920, 1080))
    pipe = Pipeline(cfg, backend)
    for t, hand in frames:
        for ev in pipe.step(hand, t):
            if ev.name != "pointer_move":
                print(f"{t:7.3f}s  event {ev.name}{f' {ev.value:+.0f}' if ev.value else ''}")
    pipe.shutdown()
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    from gesturectl.capture import Camera
    from gesturectl.tracking import HandTracker

    tracker = HandTracker(args.model)
    cam = Camera(args.camera, api=args.camera_api)
    frames: list[Frame] = []
    try:
        cam.start()
        for n in range(3, 0, -1):
            print(f"recording in {n}...")
            time.sleep(1)
        print(f"recording {args.seconds:.0f}s: perform the gesture now")
        start = time.monotonic()
        while time.monotonic() - start < args.seconds:
            item = cam.read()
            if item is None:
                continue
            image, t = item
            frames.append((t - start, tracker.detect(image, t)))
    finally:
        cam.stop()
        tracker.close()
    save_sequence(args.out, frames, cam.aspect)
    seen = sum(1 for _, h in frames if h is not None)
    print(f"saved {len(frames)} frames ({seen} with a hand) to {args.out}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from gesturectl.app import run_live
    from gesturectl.killswitch import KillSwitch

    cfg = _load(args)
    if args.start_engaged:
        cfg.safety.start_engaged = True
    live = bool(args.live and args.backend != "dryrun")
    backend = make_backend(args.backend, live, args.serial)
    if live:
        print(
            f"LIVE: real input will be sent. Kill switch: {cfg.safety.kill_switch}. "
            "Also: move the physical mouse to a screen corner to abort."
        )
    else:
        print("DRY-RUN: actions are only logged. Add --live to send real input.")

    def make_ks(cb):  # type: ignore[no-untyped-def]
        return KillSwitch(cfg.safety.kill_switch, cb)

    return run_live(
        cfg,
        backend,
        live=live,
        camera_index=args.camera,
        camera_api=args.camera_api,
        model_path=args.model,
        show_window=not args.no_window,
        max_seconds=args.max_seconds,
        make_killswitch=make_ks if live or args.backend != "dryrun" else None,
    )


def cmd_benchmark_jester(args: argparse.Namespace) -> int:
    from gesturectl import jester_benchmark

    sys.argv = ["jester_benchmark", *args.rest]  # forwarded, e.g. --iters 5 --threads 4
    jester_benchmark.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gesturectl", description="Hand-gesture computer control.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", type=Path, help="YAML merged over the packaged profile")
        sp.add_argument("--backend", choices=["windows", "android", "dryrun"], default="windows")
        sp.add_argument("--profile", choices=list(PROFILES), help="override the config profile")

    run = sub.add_parser("run", help="start the webcam control loop (dry-run unless --live)")
    common(run)
    run.add_argument("--live", action="store_true", help="actually send input (default: log only)")
    run.add_argument("--serial", help="ADB device serial (android backend)")
    run.add_argument("--camera", type=int, default=0)
    run.add_argument("--camera-api", choices=["auto", "msmf", "dshow", "any"], default="auto")
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--no-window", action="store_true")
    run.add_argument("--max-seconds", type=float)
    run.add_argument("--start-engaged", action="store_true", help="skip the engage gesture")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("replay", help="run a recorded landmark sequence (no camera)")
    common(rep)
    rep.add_argument("sequence", type=Path)
    rep.set_defaults(func=cmd_replay)

    rec = sub.add_parser("record", help="record landmarks from the camera to a JSON sequence")
    rec.add_argument("out", type=Path)
    rec.add_argument("--seconds", type=float, default=5.0)
    rec.add_argument("--camera", type=int, default=0)
    rec.add_argument("--camera-api", choices=["auto", "msmf", "dshow", "any"], default="auto")
    rec.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    rec.set_defaults(func=cmd_record)

    chk = sub.add_parser("check-config", help="validate a config and list its bindings")
    common(chk)
    chk.set_defaults(func=cmd_check_config)

    jb = sub.add_parser("benchmark-jester", help="CPU latency of the optional Jester model")
    jb.set_defaults(func=cmd_benchmark_jester)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command == "benchmark-jester":
        args.rest = extra  # options are forwarded to the benchmark's own parser
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s"
    )
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
