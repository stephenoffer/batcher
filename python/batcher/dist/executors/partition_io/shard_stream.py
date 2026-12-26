"""Writing one shard of a distributed write as its rows arrive.

A worker that held its shard before writing it needed memory for its whole share of the
result. A relational shard and a `map_batches` one both stream through here, so a file's name
and size do not depend on which kind of stage produced its rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pyarrow as pa

from batcher.io.base._layout import FileLayout
from batcher.io.manifest import WrittenFile
from batcher.plan.types import logical_bytes

__all__ = ["shard_streams", "stream_shard"]


def shard_streams(sink: Any, partition_by: list[str] | None, layout: FileLayout | None) -> bool:
    """Whether a shard can be written as its rows arrive; `_write_plan_shard` says what cannot."""
    if partition_by or not hasattr(sink, "write_stream_shard"):
        return False
    return layout is None or (layout.num_files or 1) <= 1


def stream_shard(
    sink: Any,
    mapped: Iterator[pa.RecordBatch],
    path: str,
    idx: int,
    layout: FileLayout | None,
    resume: bool,
) -> tuple[list[WrittenFile], pa.Schema | None]:
    """Write one shard's batches as they arrive, returning its files and their schema.

    Args:
        sink: A sink `shard_streams` accepts.
        mapped: The shard's output, consumed one batch at a time.
        path: The destination directory.
        idx: This shard's index.
        layout: The caller's file-sizing request, resolved for this shard.
        resume: Skip a part file a previous attempt already finished.

    Returns:
        The files written and their schema, or no files and `None` when `mapped` is empty.
    """
    first = next(mapped, None)
    if first is None:
        # No rows at all. The driver writes one empty file centrally for the whole write
        # (it is the only party that knows *every* shard was empty), so a shard that
        # writes its own here would leave an extra empty part beside the real ones.
        return [], None
    from itertools import chain

    stream = chain([first], mapped)
    cap = _stream_rows_per_file(first, layout)
    if cap is None:
        # One file per shard, named exactly as the materializing path named it, so a
        # `resume` re-run and a reader's glob both see the same layout as before.
        written = sink.write_stream_shard(
            stream, path, file_index=idx, schema=first.schema, resume=resume
        )
        return [written], first.schema
    files = sink.write_stream_parts(
        stream,
        path,
        max_rows_per_file=cap,
        schema=first.schema,
        file_index=idx,
        resume=resume,
    )
    return files, first.schema


def _stream_rows_per_file(first: pa.RecordBatch, layout: FileLayout | None) -> int | None:
    """The row cap a streaming shard rolls files over at, or None for one file per shard.

    `target_bytes_per_file` is resolved against the *first batch's* bytes-per-row rather
    than the shard's, because a streaming shard never holds its own total. Both are
    estimates of the same ratio, and a batch of 16,384 rows is a large enough sample of it
    that the resulting files land near the target.
    """
    if layout is None or layout.is_default:
        return None
    if layout.max_rows_per_file is not None:
        return layout.max_rows_per_file
    if layout.target_bytes_per_file is not None and (width := logical_bytes(first)) > 0:
        return max(1, first.num_rows * layout.target_bytes_per_file // width)
    return None
