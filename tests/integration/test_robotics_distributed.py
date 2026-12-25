"""`batcher.robotics` gives the same rows on several workers as on one node.

Every function here is a composition of joins and ordered windows keyed on a recording, so a
wrong shuffle would pair one robot's readings with another's or cut a window at a partition
edge. The timestamps are unique within a run and the two streams never tie, so the answer is
fully determined and the comparison can be exact up to float rounding.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col
from batcher.robotics import (
    absolute_trajectory_error,
    action_chunks,
    interpolate_poses,
    path_length,
    relative_pose_error,
    synchronize,
)

pytest.importorskip("ray", reason="distributed path requires ray")

pytestmark = pytest.mark.integration

POSE = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
RUNS, STEPS, FILES = 24, 400, 4


@pytest.fixture(scope="module")
def logs(tmp_path_factory) -> tuple[str, str]:
    """A 100-tick pose track and a faster sensor, each shuffled across several files."""
    root = tmp_path_factory.mktemp("robot_logs")
    rng = np.random.default_rng(3)
    run = np.repeat(np.arange(RUNS), STEPS)
    t = np.tile(np.arange(STEPS) * 100, RUNS)
    yaw = rng.uniform(-1.5, 1.5, run.size)
    track = {"run": run, "t": t}
    track |= {c: rng.normal(size=run.size) for c in ("tx", "ty", "tz")}
    track |= {"qx": np.zeros(run.size), "qy": np.zeros(run.size)}
    track |= {"qz": np.sin(yaw / 2), "qw": np.cos(yaw / 2)}
    # Offsets of 7 and 41 ticks from the track: never equidistant from two poses.
    sensor = {
        "run": np.repeat(run, 2),
        "t": np.stack([t + 7, t + 41], axis=1).ravel(),
        "value": rng.normal(size=run.size * 2),
    }
    paths = []
    for name, columns in (("track", track), ("sensor", sensor)):
        table = pa.table(columns)
        table = table.take(rng.permutation(table.num_rows))
        size = table.num_rows // FILES
        for part in range(FILES):
            pq.write_table(table.slice(part * size, size), root / f"{name}-{part}.parquet")
        paths.append(str(root / f"{name}-*.parquet"))
    return paths[0], paths[1]


def _synchronize(track, sensor):
    return synchronize(track.select("run", "t", "tx"), {"s": sensor}, on="t", by="run")


def _two_streams(track, sensor):
    streams = {"near": sensor, "same": sensor.select("run", "t", twice=col("value") * 2)}
    return synchronize(track.select("run", "t", "tx"), streams, on="t", by="run")


def _one_recording(track, sensor):
    """No `by`, so there is no key to co-partition the two as-of joins on."""
    return interpolate_poses(
        sensor.filter(col("run") == 0), track.filter(col("run") == 0).drop("run"), on="t"
    )


def _aligned_then_scored(track, sensor):
    return _two_streams(track, sensor).group_by("run").agg(total=col("same_twice").sum())


def _interpolate(track, sensor):
    return interpolate_poses(sensor, track, on="t", by="run")


def _chunks(track, sensor):
    steps = track.select(episode_index=col("run"), frame_index=col("t"), action=col("tx"))
    return action_chunks(steps, horizon=8)


def _estimate(track):
    return track.with_columns(est_x=col("tx") + 0.25)


def _absolute(track, sensor):
    return absolute_trajectory_error(_estimate(track), ["est_x", *POSE[1:]], POSE, by="run")


def _relative(track, sensor):
    return relative_pose_error(_estimate(track), ["est_x", *POSE[1:]], POSE, order_by="t", by="run")


def _length(track, sensor):
    return path_length(track, order_by="t", by="run")


@pytest.mark.parametrize(
    "build",
    [
        _synchronize,
        _two_streams,
        _aligned_then_scored,
        _interpolate,
        _one_recording,
        _chunks,
        _absolute,
        _relative,
        _length,
    ],
)
def test_two_workers_match_one_node(build, logs) -> None:
    query = build(*(bt.read.parquet(path) for path in logs))
    single = query.collect(distributed=False)
    fleet = query.collect(distributed=True, num_workers=2)
    assert single.num_rows >= RUNS
    assert fleet.schema.types == single.schema.types
    assert_same(fleet, duckdb.from_arrow(single))
