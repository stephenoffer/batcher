"""Scoring a 3D detector, and drawing its boxes on the camera image.

A detection counts when it overlaps a labelled box enough, and the usual test is
intersection over union. A detector often places a car correctly on the road and misjudges
its height, so benchmarks report the overlap seen from above as well.

    python examples/robotics/detection_scoring.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batcher as bt
from batcher import col

BOX = ("x", "y", "z", "length", "width", "height", "yaw")


def main() -> None:
    labels = bt.from_pydict(
        {
            "frame": [0, 0, 1],
            "label": [10, 11, 12],
            "x": [12.0, 30.0, 8.0],
            "y": [2.0, -4.0, 0.0],
            "z": [0.8, 0.9, 0.8],
            "length": [4.5, 4.2, 4.5],
            "width": [1.8, 1.8, 1.9],
            "height": [1.6, 1.7, 1.6],
            "yaw": [0.1, 1.5, 0.0],
        }
    )
    # The first detection is good, the second floats a metre too high, the third is a ghost.
    detections = bt.from_pydict(
        {
            "frame": [0, 0, 1],
            "score": [0.9, 0.8, 0.4],
            "x": [12.1, 30.0, 40.0],
            "y": [2.0, -4.0, 9.0],
            "z": [0.8, 1.9, 0.8],
            "length": [4.4, 4.2, 4.5],
            "width": [1.8, 1.8, 1.8],
            "height": [1.6, 1.7, 1.6],
            "yaw": [0.12, 1.5, 0.0],
        }
    ).rename({c: f"d_{c}" for c in BOX})

    # Every pair in a frame, scored. The join is on the frame, so this distributes.
    pairs = labels.join(detections, on="frame").with_columns(
        iou=bt.box_3d_iou(BOX, tuple(f"d_{c}" for c in BOX)),
        bev=bt.box_3d_iou_bev(BOX, tuple(f"d_{c}" for c in BOX)),
    )
    best = pairs.group_by("label").agg(iou=col("iou").max(), bev=col("bev").max())
    scored = best.sort("label").to_pydict()
    for label, iou, bev in zip(*scored.values(), strict=True):
        print(f"label {label}: 3D {iou:.2f}, from above {bev:.2f}")
    assert scored["iou"][0] > 0.9
    assert scored["iou"][1] < 0.5 < scored["bev"][1]
    assert scored["iou"][2] == 0.0

    # The camera looks along the vehicle's X axis, so its optical frame is Z forward,
    # X right, Y down.
    optical = (col("y") * -1.0, col("z") * -1.0 + 1.5, col("x"))
    pixels = labels.select("label", **bt.camera_project(optical, (1000.0, 1000.0, 960.0, 540.0)))
    seen = pixels.filter(col("u").between(0, 1920) & col("v").between(0, 1080)).sort("label")
    print("centers in the image:", seen.select("label", "u", "v").to_pydict())
    assert seen.count() == 3


if __name__ == "__main__":
    main()
