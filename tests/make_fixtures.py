"""Regenerate tests/fixtures/*.json (synthetic landmark sequences with tracker-like jitter).

    python tests/make_fixtures.py

Replace or add files recorded from a real camera with `gesturectl record`.
"""

from __future__ import annotations

from pathlib import Path

from gesturectl.landmarks import save_sequence
from synth import Scenario

OUT = Path(__file__).parent / "fixtures"


def scenarios() -> dict[str, Scenario]:
    def sc() -> Scenario:
        return Scenario(noise=0.002, seed=7)

    out: dict[str, Scenario] = {}
    s = sc().run("point", 0.6, start=(0.4, 0.85), end=(0.5, 0.85))
    s.run("point", 0.1, start=(0.5, 0.85), pinch=("index", 0.0, 1.0))
    s.run("point", 0.05, start=(0.5, 0.85), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.5, 0.85), pinch=("index", 1.0, 0.0)).run("point", 0.3)
    out["click"] = s

    s = sc().run("peace", 0.6, start=(0.5, 0.85))
    s.run("peace", 0.1, pinch=("middle", 0.0, 1.0)).run("peace", 0.05, pinch=("middle", 1.0, 1.0))
    s.run("peace", 0.1, pinch=("middle", 1.0, 0.0)).run("peace", 0.3)
    out["right_click"] = s

    s = sc().run("point", 0.6, start=(0.45, 0.85))
    s.run("point", 0.1, start=(0.45, 0.85), pinch=("index", 0.0, 1.0))
    s.run("point", 0.9, start=(0.45, 0.85), end=(0.6, 0.8), pinch=("index", 1.0, 1.0))
    s.run("point", 0.1, start=(0.6, 0.8), pinch=("index", 1.0, 0.0)).run(
        "point", 0.3, start=(0.6, 0.8)
    )
    out["drag_drop"] = s

    s = sc().run("point", 0.6).run("point", 0.1, pinch=("index", 0.0, 1.0))
    s.run("point", 0.6, pinch=("index", 1.0, 1.0)).gap(0.8)
    out["hand_lost_mid_drag"] = s

    s = sc().run("three", 0.5, start=(0.35, 0.85))
    s.run("three", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("three", 0.3, start=(0.65, 0.85))
    s.run("fist", 0.4, start=(0.65, 0.85))
    out["alt_tab"] = s

    s = sc().run("peace", 0.5, start=(0.35, 0.85))
    s.run("peace", 0.25, start=(0.35, 0.85), end=(0.65, 0.85)).run("peace", 0.9, start=(0.65, 0.85))
    s.run("peace", 0.25, start=(0.65, 0.85), end=(0.35, 0.85)).run("peace", 0.3, start=(0.35, 0.85))
    out["tab_switch"] = s

    s = (
        sc()
        .run("peace", 0.5, start=(0.5, 0.85))
        .run("peace", 1.0, start=(0.5, 0.85), end=(0.5, 0.65))
    )
    out["scroll_up"] = s

    s = sc().run("shaka", 0.5, start=(0.5, 0.6)).run("shaka", 1.0, start=(0.5, 0.6), end=(0.5, 0.8))
    out["volume_down"] = s

    s = sc().run("point", 1.5, score=0.3)
    out["low_confidence"] = s
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, scenario in scenarios().items():
        save_sequence(OUT / f"{name}.json", scenario.frames)
        print(f"{name}: {len(scenario.frames)} frames")


if __name__ == "__main__":
    main()
