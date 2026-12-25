"""Robot and vehicle logs: align sensors, cut training windows, score trajectories.

Each function takes a `Dataset` and returns one, and is built from the joins, windows and
rigid-body expressions of the public API. Nothing here is a second execution path, so an
aligned log optimizes, spills and distributes the way any other query does.

`bt.read.mcap` and `bt.read.lerobot` read the logs. `synchronize` puts sensors
sampling at different rates onto one clock, and `interpolate_poses` gives each measurement
the pose at its own timestamp. `action_chunks` and `delta_windows` cut the windows a policy
trains on. `absolute_trajectory_error`, `relative_pose_error` and `path_length` score a
trajectory.
"""

from __future__ import annotations

from batcher.robotics.sync import interpolate_poses, synchronize
from batcher.robotics.trajectory import (
    absolute_trajectory_error,
    path_length,
    relative_pose_error,
)
from batcher.robotics.windows import action_chunks, delta_windows

__all__ = [
    "absolute_trajectory_error",
    "action_chunks",
    "delta_windows",
    "interpolate_poses",
    "path_length",
    "relative_pose_error",
    "synchronize",
]
