"""From two sensor streams to the action chunks a policy trains on.

The camera sets the pace and the arm runs five times faster. `synchronize` gives each frame
the arm reading nearest to it, and `action_chunks` pairs each frame with the actions that
follow, padding at the end of a demonstration instead of running into the next one.

    python examples/robotics/training_windows.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batcher as bt
from batcher import col
from batcher.robotics import action_chunks, synchronize

HORIZON = 4


def main() -> None:
    # Two demonstrations. The arm's clock runs 3 ms behind the camera's.
    frames = bt.from_pydict(
        {
            "demo": [d for d in range(2) for _ in range(6)],
            "t": [i * 100 for _ in range(2) for i in range(6)],
        }
    )
    arm = bt.from_pydict(
        {
            "demo": [d for d in range(2) for _ in range(30)],
            "t": [i * 20 + 3 for _ in range(2) for i in range(30)],
            "joints": [[d + i / 100, -i / 100] for d in range(2) for i in range(30)],
        }
    )

    steps = synchronize(frames, {"arm": arm}, on="t", by="demo", tolerance=10)
    worst = steps.agg(gap=(col("arm_t") - col("t")).abs().max()).to_pydict()["gap"][0]
    print(f"{steps.count()} frames aligned, worst gap {worst} ms")
    assert worst == 3

    train = action_chunks(steps, HORIZON, action="arm_joints", by="demo", order_by="t")
    rows = train.sort("demo", "t").to_pydict()
    print("first chunk:", rows["arm_joints"][0])
    print("last chunk's padding:", rows["arm_joints_is_pad"][5])

    # The second demonstration's joints start at 1.0, so any value at or past it in the
    # first one would mean a chunk had crossed over.
    first_demo = [c for d, c in zip(rows["demo"], rows["arm_joints"], strict=True) if d == 0]
    assert all(joints[0] < 1.0 for chunk in first_demo for joints in chunk)
    assert rows["arm_joints_is_pad"][5] == [False, True, True, True]
    assert all(len(chunk) == HORIZON for chunk in rows["arm_joints"])


if __name__ == "__main__":
    main()
