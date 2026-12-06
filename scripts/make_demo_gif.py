"""Render docs/demo.gif from the recorded landmark fixtures (no camera needed).

The clips are SYNTHETIC hands (tests/fixtures) pushed through the real Pipeline in dry-run, so
the GIF shows what the gesture engine does, not what a camera sees. Replace it with a
screen-capture of a real `gesturectl run` session whenever you have one.

Needs Pillow (`pip install pillow`); it is not a dependency of the package.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gesturectl.backends.dryrun import DryRunBackend  # noqa: E402
from gesturectl.config import load_config  # noqa: E402
from gesturectl.landmarks import load_sequence  # noqa: E402
from gesturectl.overlay import OverlayState, Stats, draw  # noqa: E402
from gesturectl.pipeline import Pipeline  # noqa: E402

CLIPS = [
    ("click", "Pinch: left click"),
    ("drag_drop", "Pinch + hold + move: drag and drop"),
    ("alt_tab", "Three fingers, swipe: Alt+Tab"),
    ("tab_switch", "Two fingers, swipe: browser tabs"),
    ("scroll_up", "Two fingers, move up: scroll"),
    ("volume_down", "Shaka, move down: volume"),
]
W, H, STEP = 480, 270, 2  # render every STEP-th frame to keep the file small


def render_clip(name: str, title: str) -> list[np.ndarray]:
    cfg = load_config(overrides={"safety": {"start_engaged": True}})
    pipe = Pipeline(cfg, DryRunBackend(quiet=True))
    state, stats = OverlayState(live=False), Stats()
    canvas = np.full((H, W, 3), 32, np.uint8)
    out: list[np.ndarray] = []
    for i, (t, hand) in enumerate(load_sequence(ROOT / "tests" / "fixtures" / f"{name}.json")):
        events = pipe.step(hand, t)
        state.engaged = pipe.safety.engaged
        state.pose = pipe.recognizer.pose.value
        state.pinching = pipe.recognizer.pinching
        state.note(events)
        if i % STEP:
            continue
        img = draw(canvas, hand, stats, state)
        # The stats line would show offline replay speed, which says nothing about real latency.
        cv2.rectangle(img, (0, 44), (W, 62), (32, 32, 32), -1)
        cv2.putText(img, "synthetic landmarks, real pipeline", (8, 58), 0, 0.45, (160, 160, 160), 1)
        cv2.putText(img, title, (8, H - 12), 0, 0.55, (255, 255, 255), 1)
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    pipe.shutdown()
    return out


def main() -> int:
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is required: pip install pillow", file=sys.stderr)
        return 1
    frames = [f for name, title in CLIPS for f in render_clip(name, title)]
    images = [Image.fromarray(f).quantize(colors=64) for f in frames]
    out = ROOT / "docs" / "demo.gif"
    out.parent.mkdir(exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=66, loop=0, optimize=True)
    print(f"{out}: {len(images)} frames, {out.stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
