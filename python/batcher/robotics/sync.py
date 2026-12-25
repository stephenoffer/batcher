"""Putting sensors that sample at different rates onto one clock.

Every function here is a composition of `Dataset.join_asof` and the rigid-body expressions,
so it adds no operator of its own: an aligned log optimizes, spills and distributes the way
the joins underneath it do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING

from batcher._internal.errors import PlanError
from batcher.plan.expr_ir import col, when
from batcher.plan.functions.spatial import pose_interpolate

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["interpolate_poses", "synchronize"]

#: The seven columns of a pose: a translation, then a scalar-last quaternion.
_POSE_COLUMNS = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")


def _keys(by: str | Sequence[str] | None) -> list[str]:
    return [] if by is None else [by] if isinstance(by, str) else list(by)


def _require(ds: Dataset, names: Sequence[str], what: str) -> None:
    missing = [n for n in names if n not in ds.columns]
    if missing:
        raise PlanError(f"{what} has no column(s) {missing}; available: {sorted(ds.columns)}")


def synchronize(
    reference: Dataset,
    streams: Mapping[str, Dataset],
    *,
    on: str,
    by: str | Sequence[str] | None = None,
    tolerance: int | float | str | timedelta | None = None,
    drop_incomplete: bool = False,
) -> Dataset:
    """Align several sensor streams onto one reference stream's timestamps.

    Each reference row takes the nearest-in-time row of every stream. The result keeps the
    reference's columns and adds each stream's columns under ``<stream>_``, including its
    own timestamp, so how far a match really was stays visible.

    Args:
        reference: The stream whose timestamps the result keeps, usually the slowest sensor.
        streams: The streams to align, by the name their columns are prefixed with.
        on: The timestamp column, present in every stream.
        by: Column(s) identifying a recording, matched exactly, so one robot's reading is
            never paired with another's.
        tolerance: The furthest a match may be from the reference timestamp. ``None``
            accepts any distance.
        drop_incomplete: Drop a reference row that any stream has no match for, instead of
            keeping it with nulls.

    Returns:
        One row per reference row, or fewer with `drop_incomplete`.

    Raises:
        PlanError: If `streams` is empty, a column is missing, or a prefixed name collides.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import synchronize
            >>> camera = bt.from_pydict({"t": [0, 100], "frame": [0, 1]})
            >>> imu = bt.from_pydict({"t": [2, 52, 98], "gyro": [0.1, 0.2, 0.3]})
            >>> synchronize(camera, {"imu": imu}, on="t").sort("t").to_pydict()
            {'t': [0, 100], 'frame': [0, 1], 'imu_t': [2, 98], 'imu_gyro': [0.1, 0.3]}
    """
    if not streams:
        raise PlanError("synchronize() needs at least one stream to align")
    keys = _keys(by)
    _require(reference, [on, *keys], "the reference stream")
    out = reference
    for name, stream in streams.items():
        _require(stream, [on, *keys], f"stream {name!r}")
        renamed = {c: f"{name}_{c}" for c in stream.columns if c not in keys}
        clash = sorted(set(renamed.values()) & set(out.columns))
        if clash:
            raise PlanError(f"aligning stream {name!r} would overwrite column(s) {clash}")
        # The right-hand key is dropped by an as-of join, so its copy carries the match time.
        right = stream.select(
            *keys, **{new: col(old) for old, new in renamed.items()}, __sync_t=col(on)
        )
        out = out.join_asof(
            right,
            left_on=on,
            right_on="__sync_t",
            by=keys or None,
            direction="nearest",
            tolerance=tolerance,
        )
        out = out.select(*(c for c in out.columns if c != "__sync_t"))
        if drop_incomplete:
            out = out.filter(col(f"{name}_{on}").is_not_null())
    return out


def interpolate_poses(
    measurements: Dataset,
    poses: Dataset,
    *,
    on: str,
    by: str | Sequence[str] | None = None,
    pose: Sequence[str] = _POSE_COLUMNS,
    max_gap: int | float | str | timedelta | None = None,
    prefix: str = "",
) -> Dataset:
    """Attach the pose at each measurement's own timestamp, interpolated between logged poses.

    The pose before and the pose after each measurement are found with two as-of joins. The
    translation is then interpolated linearly and the rotation spherically, which keeps a
    turning vehicle's sweep from bending the way interpolating components does.

    A measurement outside the logged range gets null pose columns. Extrapolating a
    trajectory past its last fix invents motion, so it is left to the caller.

    Args:
        measurements: The rows that need a pose, such as lidar returns or detections.
        poses: The trajectory, one row per logged pose, with distinct timestamps.
        on: The timestamp column, present in both.
        by: Column(s) identifying a recording, matched exactly.
        pose: The seven pose columns in `poses`, translation first, then ``(x, y, z, w)``.
        max_gap: The furthest a logged pose may be from the measurement on either side.
            ``None`` accepts any gap, which interpolates straight through a dropout.
        prefix: Prepended to the output columns ``tx``/``ty``/``tz``/``qx``/``qy``/``qz``/``qw``.

    Returns:
        `measurements` with the seven pose columns added.

    Raises:
        PlanError: If a column is missing, `pose` is not seven names, or an output collides.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import interpolate_poses
            >>> level = {"qx": [0.0, 0.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0], "qw": [1.0, 1.0]}
            >>> track = bt.from_pydict(
            ...     {"t": [0, 100], "tx": [0.0, 10.0], "ty": [0.0, 0.0], "tz": [0.0, 0.0], **level}
            ... )
            >>> hits = bt.from_pydict({"t": [25, 100, 101]})
            >>> interpolate_poses(hits, track, on="t").sort("t").select("t", "tx").to_pydict()
            {'t': [25, 100, 101], 'tx': [2.5, 10.0, None]}
    """
    names = list(pose)
    if len(names) != len(_POSE_COLUMNS):
        raise PlanError(f"pose needs seven column names, translation then rotation; got {names}")
    keys = _keys(by)
    _require(measurements, [on, *keys], "the measurements")
    _require(poses, [on, *keys, *names], "the poses")
    outputs = [f"{prefix}{c}" for c in _POSE_COLUMNS]
    clash = sorted(set(outputs) & set(measurements.columns))
    if clash:
        raise PlanError(f"pose column(s) {clash} already exist; pass a different prefix")

    out = measurements
    for side, direction in (("a", "backward"), ("b", "forward")):
        bracket = poses.select(
            *keys,
            **{f"__{side}_{c}": col(n) for c, n in zip(_POSE_COLUMNS, names, strict=True)},
            **{f"__{side}_t": col(on), f"__{side}_key": col(on)},
        )
        out = out.join_asof(
            bracket,
            left_on=on,
            right_on=f"__{side}_key",
            by=keys or None,
            direction=direction,
            tolerance=max_gap,
        )
    since = (col(on) - col("__a_t")).cast("int64").cast("float64")
    span = (col("__b_t") - col("__a_t")).cast("int64").cast("float64")
    if _is_number(measurements, on):
        since = (col(on) - col("__a_t")).cast("float64")
        span = (col("__b_t") - col("__a_t")).cast("float64")
    # A measurement stamped exactly on a pose has that pose on both sides and a zero span.
    fraction = when(span == 0.0).then(0.0).otherwise(since / span)
    moved = pose_interpolate(
        tuple(f"__a_{c}" for c in _POSE_COLUMNS),
        tuple(f"__b_{c}" for c in _POSE_COLUMNS),
        fraction,
        prefix=prefix,
    )
    return out.with_columns(**moved).select(*measurements.columns, *outputs)


def _is_number(ds: Dataset, name: str) -> bool:
    import pyarrow as pa

    kind = ds.schema.field(name).type
    return pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_decimal(kind)
