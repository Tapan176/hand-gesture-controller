"""CPU latency benchmark for the Jester R(2+1)D-18 model.

Latency does not depend on weight values, so this runs with random weights unless
``--weights`` points at a real state_dict. Only latency is measured here, never accuracy.

Run: ``python -m gesturectl.jester_benchmark``
"""

from __future__ import annotations

import argparse
import platform
import statistics
import time
from pathlib import Path

NUM_CLASSES = 27
IMG_SIZE = 112


def build_model(weights: Path | None) -> object:
    import torch
    import torchvision

    model = torchvision.models.video.r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        # Training wrapped the backbone in GestureRecognitionModel -> keys start with "backbone.".
        state = {k.removeprefix("backbone."): v for k, v in state.items()}
        model.load_state_dict(state)
    return model.eval()


def bench(
    model: object, frames: int, threads: int, channels_last: bool, iters: int, warmup: int
) -> list[float]:
    import torch

    torch.set_num_threads(threads)
    net = model
    x = torch.randn(1, 3, frames, IMG_SIZE, IMG_SIZE)
    if channels_last:
        net = net.to(memory_format=torch.channels_last_3d)  # type: ignore[attr-defined]
        x = x.contiguous(memory_format=torch.channels_last_3d)
    times: list[float] = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            net(x)  # type: ignore[operator]
            dt = (time.perf_counter() - t0) * 1000
            if i >= warmup:
                times.append(dt)
    return times


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 6, 12])
    p.add_argument("--frames", type=int, nargs="+", default=[32, 16])
    args = p.parse_args()

    import torch

    print(
        f"python {platform.python_version()} | torch {torch.__version__} | {platform.processor()}"
    )
    print(f"weights: {args.weights or 'random (latency only)'}")
    model = build_model(args.weights)
    print(
        f"{'frames':>6} {'threads':>7} {'layout':>13} {'median ms':>10} {'p95 ms':>9} {'min ms':>8}"
    )
    for frames in args.frames:
        for threads in args.threads:
            for cl in (False, True):
                t = bench(model, frames, threads, cl, args.iters, args.warmup)
                p95 = sorted(t)[max(0, int(len(t) * 0.95) - 1)]
                layout = "channels_last" if cl else "default"
                print(
                    f"{frames:>6} {threads:>7} {layout:>13} "
                    f"{statistics.median(t):>10.0f} {p95:>9.0f} {min(t):>8.0f}"
                )


if __name__ == "__main__":
    main()
