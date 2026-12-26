"""Scoring a trajectory: how far an estimate is from the truth, and how far it travelled."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from batcher._internal.errors import PlanError
from batcher.plan.expr_ir import col, when
from batcher.plan.expr_ir.nodes import first_value
from batcher.plan.functions.spatial import (
    distance_3d,
    norm_3d,
    quat_angle,
    quat_angular_distance,
    se3_compose,
    se3_inverse,
)

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["absolute_trajectory_error", "path_length", "relative_pose_error"]


def _keys(ds: Dataset, by: str | Sequence[str] | None, needed: Sequence[str]) -> list[str]:
    keys = [] if by is None else [by] if isinstance(by, str) else list(by)
    missing = [c for c in (*keys, *needed) if c not in ds.columns]
    if missing:
        raise PlanError(f"no column(s) {missing}; available: {sorted(ds.columns)}")
    return keys


def _score(ds: Dataset, keys: list[str]) -> Dataset:
    aggs = {
        "poses": col("__m").count(),
        "translation_rmse": (col("__m") * col("__m")).mean().sqrt(),
        "translation_max": col("__m").max(),
        "rotation_rmse": (col("__r") * col("__r")).mean().sqrt(),
        "rotation_max": col("__r").max(),
    }
    return ds.group_by(*keys).agg(**aggs) if keys else ds.agg(**aggs)


def _named(pose: Sequence[str]) -> tuple[str, ...]:
    if len(pose) != 7:
        raise PlanError(f"a pose is seven columns, translation then rotation; got {list(pose)}")
    return tuple(pose)


def absolute_trajectory_error(
    ds: Dataset,
    estimate: Sequence[str],
    truth: Sequence[str],
    *,
    by: str | Sequence[str] | None = None,
) -> Dataset:
    """Score an estimated trajectory against ground truth, pose by pose.

    Compares poses as they are given. No alignment is fitted, so both trajectories must
    already be in the same frame; an estimate that is right up to a constant offset scores
    that offset. Use `relative_pose_error` when only the motion should count.

    Args:
        ds: One row per pose, holding the estimate and the truth side by side.
        estimate: The seven estimated pose columns, translation first.
        truth: The seven true pose columns, in the same layout.
        by: Column(s) to score separately, such as the run or the scenario.

    Returns:
        One row per group with ``poses``, ``translation_rmse``, ``translation_max``,
        ``rotation_rmse`` and ``rotation_max``. Rotations are in radians.

    Raises:
        PlanError: If a pose is not seven columns, or a column is missing.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import absolute_trajectory_error
            >>> pose = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
            >>> row = {c: [0.0, 0.0] for c in pose[:-1]} | {"qw": [1.0, 1.0]}
            >>> ds = bt.from_pydict(row | {"ex": [3.0, 4.0]})
            >>> got = absolute_trajectory_error(ds, ["ex", *pose[1:]], pose).to_pydict()
            >>> round(got["translation_rmse"][0], 4), got["translation_max"]
            (3.5355, [4.0])
    """
    est, ref = _named(estimate), _named(truth)
    keys = _keys(ds, by, [*est, *ref])
    errors = ds.select(
        *keys,
        __m=distance_3d(est[:3], ref[:3]),
        __r=quat_angular_distance(*est[3:], *ref[3:]),
    )
    return _score(errors, keys)


def relative_pose_error(
    ds: Dataset,
    estimate: Sequence[str],
    truth: Sequence[str],
    *,
    order_by: str,
    step: int = 1,
    by: str | Sequence[str] | None = None,
) -> Dataset:
    """Score the motion between poses `step` rows apart, which is odometry drift.

    A constant offset between the two trajectories costs nothing here, because only the
    motion from one pose to a later one is compared.

    Args:
        ds: One row per pose, holding the estimate and the truth side by side.
        estimate: The seven estimated pose columns, translation first.
        truth: The seven true pose columns, in the same layout.
        order_by: The column ordering poses within a run.
        step: How many rows ahead the second pose is.
        by: Column(s) identifying a run. Motion is never measured across two runs.

    Returns:
        One row per group, in the columns `absolute_trajectory_error` returns.

    Raises:
        PlanError: If `step` is not positive, a pose is not seven columns, or a column is
            missing.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import relative_pose_error
            >>> pose = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
            >>> row = {c: [0.0, 0.0] for c in pose[:-1]} | {"qw": [1.0, 1.0]}
            >>> # The estimate is 5 m off throughout and moves exactly as the truth does.
            >>> ds = bt.from_pydict(row | {"ex": [5.0, 5.0], "i": [0, 1]})
            >>> got = relative_pose_error(ds, ["ex", *pose[1:]], pose, order_by="i")
            >>> got.select("poses", "translation_rmse").to_pydict()
            {'poses': [1], 'translation_rmse': [0.0]}
    """
    if step < 1:
        raise PlanError(f"step must be at least 1, got {step}")
    est, ref = _named(estimate), _named(truth)
    keys = _keys(ds, by, [*est, *ref, order_by])
    names = [f"{s}{i}" for s in ("__e", "__g") for i in range(7)]
    poses = ds.select(
        *keys, __o=col(order_by), **{n: col(c) for n, c in zip(names, (*est, *ref), strict=True)}
    )
    over = {"partition_by": keys, "order_by": "__o"}
    ahead = poses.with_columns(**{f"{n}n": col(n).shift(-step).over(**over) for n in names})
    motion = ahead
    for side in ("__e", "__g"):
        here = tuple(f"{side}{i}" for i in range(7))
        there = tuple(f"{side}{i}n" for i in range(7))
        back = se3_inverse(here)
        moved = se3_compose(tuple(back.values()), there, prefix=f"{side}m_")
        motion = motion.with_columns(**moved)
    axes = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
    truth_back = se3_inverse(tuple(f"__gm_{a}" for a in axes))
    error = se3_compose(tuple(truth_back.values()), tuple(f"__em_{a}" for a in axes))
    errors = motion.select(
        *keys,
        __m=norm_3d((error["tx"], error["ty"], error["tz"])),
        __r=quat_angle(error["qx"], error["qy"], error["qz"], error["qw"]),
    )
    return _score(errors, keys)


def path_length(
    ds: Dataset,
    position: Sequence[str] = ("tx", "ty", "tz"),
    *,
    order_by: str,
    by: str | Sequence[str] | None = None,
) -> Dataset:
    """Measure how far each trajectory travelled and how far it ended from its start.

    Args:
        ds: One row per position.
        position: The three position columns.
        order_by: The column ordering positions within a run.
        by: Column(s) identifying a run.

    Returns:
        One row per run with ``length``, the summed distance between consecutive positions,
        and ``displacement``, the straight-line distance from first to last.

    Raises:
        PlanError: If `position` is not three columns, or a column is missing.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import path_length
            >>> loop = bt.from_pydict(
            ...     {"i": [0, 1, 2], "tx": [0.0, 3.0, 0.0], "ty": [0.0, 4.0, 0.0], "tz": [0.0] * 3}
            ... )
            >>> path_length(loop, order_by="i").to_pydict()
            {'length': [10.0], 'displacement': [0.0]}
    """
    if len(position) != 3:
        raise PlanError(f"position needs three columns, got {list(position)}")
    keys = _keys(ds, by, [*position, order_by])
    names = ("__x", "__y", "__z")
    points = ds.select(
        *keys, __o=col(order_by), **{n: col(c) for n, c in zip(names, position, strict=True)}
    )
    over = {"partition_by": keys, "order_by": "__o"}
    steps = points.with_columns(
        **{f"{n}p": col(n).shift(1).over(**over) for n in names},
        **{f"{n}0": first_value(n).over(**over) for n in names},
        __last=col("__o").shift(-1).over(**over),
    )
    first = tuple(f"{n}0" for n in names)
    measured = steps.select(
        *keys,
        __step=distance_3d(tuple(f"{n}p" for n in names), names),
        __net=distance_3d(first, names),
        __end=col("__last").is_null(),
    )
    aggs = {
        "length": col("__step").sum(),
        "displacement": when(col("__end")).then(col("__net")).otherwise(None).max(),
    }
    out = measured.group_by(*keys).agg(**aggs) if keys else measured.agg(**aggs)
    # A run of one position has no steps to sum. It travelled nowhere, not an unknown distance.
    return out.with_columns(length=col("length").fill_null(0.0))
