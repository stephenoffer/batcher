"""How many shards a distributed write is cut into, which is how many files it leaves.

A write lays its files out the way the other engines do: by the size of the data rather than
by the size of the cluster.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from batcher._internal.mathx import ceil_div
from batcher.config import active_config
from batcher.config.env import env_int
from batcher.io.base._layout import FileLayout
from batcher.plan.types import logical_bytes

__all__ = ["collected_shards", "shard_bytes", "shard_count", "shards_within"]

# Input bytes a shard must hold before the write is cut again for the sake of parallelism.
# Every shard is a file, so without it a small write leaves one tiny file per worker. The value
# is the default of Spark's `spark.sql.files.openCostInBytes`, which serves the same purpose.
_MIN_SHARD_BYTES = env_int("BATCHER_WRITE_MIN_SHARD_BYTES", 4 << 20, floor=1)


def shard_count(total_bytes: int, workers: int, target: int) -> int:
    """How many shards a write of `total_bytes` is divided into.

    One per `target` bytes, so files keep their size as the data grows, and at least one per
    worker unless that would leave shards under `_MIN_SHARD_BYTES`.

    Args:
        total_bytes: The write's input size.
        workers: How many workers can write at once.
        target: The size one shard aims for.

    Returns:
        The shard count, at least 1.
    """
    parallel = min(workers, ceil_div(total_bytes, _MIN_SHARD_BYTES))
    return max(1, parallel, ceil_div(total_bytes, max(1, target)))


def shard_bytes(sink: Any, layout: FileLayout | None) -> int | None:
    """The input bytes one shard aims for, or None for one shard per worker.

    This is the default file size: the engine's own task budget,
    `optimizer.target_bytes_per_task`. A byte target names the file size itself and shards roll
    over to meet it, so it keeps the widest shards. A table sink has no files to size.

    Args:
        sink: The sink the shards write with.
        layout: The caller's file-sizing request.

    Returns:
        The target, or None where the data's size does not decide the shards.
    """
    if not hasattr(sink, "write_stream_shard"):
        return None
    if layout is not None and layout.target_bytes_per_file is not None:
        return None
    return active_config().optimizer.target_bytes_per_task


def shards_within(layout: FileLayout | None, parts: list[dict]) -> list[dict]:
    """Drop the shards with nothing to read from a write that names its file count.

    Each shard takes a share of `num_files`, and one with no input would waste its share.

    Args:
        layout: The caller's file-sizing request.
        parts: The planned partition descriptors.

    Returns:
        The descriptors to run, never empty unless `parts` is.
    """
    if layout is None or layout.num_files is None:
        return parts
    return [p for p in parts if "splits" in p or any(map(len, p["batches"]))] or parts[:1]


def collected_shards(sink: Any, table: pa.Table, workers: int, layout: FileLayout | None) -> int:
    """How many shards to cut an already collected result into.

    Args:
        sink: The sink the shards write with.
        table: The collected result.
        workers: How many workers can write at once.
        layout: The caller's file-sizing request.

    Returns:
        The shard count.
    """
    if layout is not None and layout.num_files is not None:
        return min(workers, layout.num_files)
    target = shard_bytes(sink, layout)
    return workers if target is None else shard_count(logical_bytes(table), workers, target)
