"""Decoding the camera frames a policy trains on, against reading them one step at a time.

A demonstration stores its images as video, and a training step needs one frame per camera.
The usual dataset class opens the file, seeks and decodes for every step it is asked for. This
measures `batcher.robotics.decode_frames` against that, with PyAV on both sides:

- **pyav_loop** does one step after another, as a single loader worker does.
- **pyav_pool** runs the same function on a thread per core, which is the fair rival.

Two orders are timed. **in order** reads whole episodes. **shuffled** draws every step at
random, which leaves little to share between steps and is the hard case for grouping.

The pixels of every engine are compared, exactly, before a time is printed.

Run:
    python benchmarks/scenarios/robotics/camera_frames.py
    python benchmarks/scenarios/robotics/camera_frames.py --episodes 64 --runs 5
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

import batcher as bt
from batcher import col
from batcher._internal.hardware import available_cpu_count
from batcher.plan.functions.collection import struct
from batcher.robotics import decode_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envinfo import machine_fingerprint, require_quiet_box, require_release_build

_FPS = 30
_SIZE = (224, 224)


def _write_episode(path: Path, frames: int, seed: int, gop: int) -> None:
    """A 640x480 H.264 clip of a moving gradient with noise, so frames differ and compress."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 24, (480, 640, 3), dtype=np.uint8)
    ramp = np.add.outer(np.arange(480), np.arange(640))[..., None] * np.array([1, 2, 3])
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=_FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 640, 480, "yuv420p", gop
        for i in range(frames):
            image = ((ramp + 5 * i) % 230).astype(np.uint8) + noise
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _one(path: str, moment: float) -> np.ndarray:
    """Open, seek and decode to the frame nearest `moment`: what a per-step dataset does."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        # A pool of steps fills the cores already; a thread pool per file slows it down.
        stream.codec_context.thread_count = 1
        base, first = float(stream.time_base), stream.start_time or 0
        container.seek(first + int(moment / base), stream=stream, backward=True)
        before, before_gap = None, float("inf")
        for frame in container.decode(stream):
            gap = abs((frame.pts - first) * base - moment)
            if gap > before_gap:
                break
            before, before_gap = frame, gap
        return before.reformat(width=_SIZE[1], height=_SIZE[0], format="rgb24").to_ndarray()


def _best(fn: Callable[[], np.ndarray], runs: int) -> tuple[float, np.ndarray]:
    best, out = float("inf"), fn()
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return best, out


def _measure(paths: list[str], times: np.ndarray, runs: int) -> dict[str, float]:
    steps = bt.from_pydict({"i": list(range(len(paths))), "p": paths, "t": times.tolist()})
    steps = steps.select("i", cam=struct(path=col("p"), timestamp=col("t")))

    def batcher() -> np.ndarray:
        table = decode_frames(steps, "cam", size=_SIZE, batch_size=512).collect()
        order = np.argsort(np.asarray(table.column("i").combine_chunks()))
        flat = [np.asarray(c.storage.flatten()) for c in table.column("cam").chunks]
        return np.concatenate(flat).reshape(-1, *_SIZE, 3)[order]

    def loop() -> np.ndarray:
        return np.stack([_one(p, t) for p, t in zip(paths, times, strict=True)])

    def pool() -> np.ndarray:
        with ThreadPoolExecutor(available_cpu_count()) as workers:
            return np.stack(list(workers.map(_one, paths, times)))

    seconds, results = {}, {}
    for name, fn, repeats in (
        ("batcher", batcher, runs),
        ("pyav_pool", pool, runs),
        ("pyav_loop", loop, 1),
    ):
        seconds[name], results[name] = _best(fn, repeats)
    for name, pixels in results.items():
        if not np.array_equal(pixels, results["pyav_loop"]):
            raise SystemExit(f"MISMATCH: {name} decoded different pixels")
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode a policy's camera frames")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--frames", type=int, default=150, help="frames in each episode")
    parser.add_argument("--gop", type=int, default=30, help="frames between keyframes")
    parser.add_argument("--runs", type=int, default=3, help="best-of-N timed repeats")
    args = parser.parse_args()
    require_release_build()
    print(machine_fingerprint())
    require_quiet_box()

    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / f"episode_{e:03d}.mp4" for e in range(args.episodes)]
        for e, file in enumerate(files):
            _write_episode(file, args.frames, e, args.gop)
        paths = [str(f) for f in files for _ in range(args.frames)]
        times = np.tile(np.arange(args.frames) / _FPS, args.episodes)
        print(f"{len(paths):,} frames, {args.episodes} clips of 640x480, keyframe every {args.gop}")
        shuffle = np.random.default_rng(0).permutation(len(paths))
        orders = {"in order": np.arange(len(paths)), "shuffled": shuffle}
        for name, order in orders.items():
            seconds = _measure([paths[i] for i in order], times[order], args.runs)
            for engine, taken in seconds.items():
                rate = len(paths) / taken
                print(
                    f"  {name:<9} {engine:<10} {taken * 1e3:>9.0f} ms {rate:>9.0f} frames/s"
                    f"   {taken / seconds['batcher']:.2f}x batcher's time"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
