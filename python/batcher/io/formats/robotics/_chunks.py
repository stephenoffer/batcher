"""Read an indexed MCAP file chunk by chunk, decoding each chunk in the engine.

The container library hands messages over one Python object at a time, which makes the
interpreter the limit on how fast a drive log can be read. The summary already says where
every chunk is and what times it covers, so this module fetches whole chunks and has the
Rust decoder turn each one into an Arrow batch, several at once.

**The order is the reference reader's.** Messages come out by ``(log_time, chunk offset,
position in the chunk)``. Chunks may overlap in time, because a recorder flushes by size
while sensors report late, so a chunk's tail is held back until no later chunk can still
precede it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import IO, Any

import numpy as np
import pyarrow as pa

from batcher._internal.hardware import available_cpu_count
from batcher._internal.native import engine

__all__ = ["ChunkRead", "chunked_batches", "plan_chunks"]

# Messages per emitted batch, matching the message-at-a-time path.
_ROWS_PER_BATCH = 8_192
# Small chunks are joined up to this much payload before they are emitted; past it the copy
# costs more than the extra batch does.
_COALESCE_BYTES = 4 << 20
# Decompressed bytes one file may have in flight. A chunk larger than this is still read,
# alone.
_INFLIGHT_BYTES = 128 << 20
_MAX_WORKERS = 8


@dataclass(frozen=True, slots=True)
class ChunkRead:
    """The chunks a query needs from one file, and what to keep out of them."""

    chunks: list[Any]
    channels: dict[int, tuple[str, str | None, str]]
    start: int | None
    end: int | None


def plan_chunks(
    summary: Any, topics: list[str] | None, start: int | None, end: int | None
) -> ChunkRead | None:
    """Choose the chunks holding `topics` within ``[start, end)``.

    Args:
        summary: The file's summary, or None when it has none.
        topics: The topics wanted, or None for all of them.
        start: The first log time wanted, in nanoseconds.
        end: The log time to stop before, in nanoseconds.

    Returns:
        The plan, or None when the summary cannot answer for the whole file. A recording
        cut short has no index, and a summary is allowed to leave out its channels.
    """
    if summary is None or not summary.chunk_indexes or summary.statistics is None:
        return None
    # A log time is unsigned, so a bound before 1970 is the same as one at it.
    start = None if start is None else max(start, 0)
    end = None if end is None else max(end, 0)
    recorded = set(summary.statistics.channel_message_counts)
    for chunk in summary.chunk_indexes:
        recorded.update(chunk.message_index_offsets)
    channels = summary.channels
    if (
        len(channels) != summary.statistics.channel_count
        or not recorded <= channels.keys()
        or any(c.schema_id and c.schema_id not in summary.schemas for c in channels.values())
    ):
        return None
    wanted = {
        cid: (
            c.topic,
            summary.schemas[c.schema_id].name if c.schema_id else None,
            c.message_encoding,
        )
        for cid, c in channels.items()
        if topics is None or c.topic in topics
    }
    chunks = [
        c
        for c in summary.chunk_indexes
        if (start is None or c.message_end_time >= start)
        and (end is None or c.message_start_time < end)
        # A chunk written without a message index says nothing about its channels.
        and (not c.message_index_offsets or not wanted.keys().isdisjoint(c.message_index_offsets))
    ]
    chunks.sort(key=lambda c: (c.message_start_time, c.chunk_start_offset))
    return ChunkRead(chunks if wanted else [], wanted, start, end)


def chunked_batches(fh: IO[bytes], plan: ChunkRead, columns: list[str]) -> Iterator[pa.RecordBatch]:
    """Yield the planned messages in log-time order.

    Args:
        fh: The file, open for reading and seekable.
        plan: What `plan_chunks` chose.
        columns: The message columns to produce, in order.

    Returns:
        An iterator of batches of at most 8,192 messages.
    """
    # Ordering needs the log time even when the query does not.
    decoded = columns if "log_time" in columns else [*columns, "log_time"]
    merged = _in_time_order(plan.chunks, _decoded(fh, plan, decoded))
    for batch in _coalesced(merged):
        yield batch if decoded is columns else batch.select(columns)


def _decoded(fh: IO[bytes], plan: ChunkRead, columns: list[str]) -> Iterator[pa.RecordBatch]:
    """Each planned chunk's batch, in plan order, decoded ahead within a byte budget."""
    if not plan.chunks:
        return
    native = engine()
    workers = min(_MAX_WORKERS, available_cpu_count(), len(plan.chunks))
    pending: deque[tuple[Future[pa.RecordBatch], int]] = deque()
    held = 0
    pool = ThreadPoolExecutor(workers, thread_name_prefix="batcher-mcap")
    try:
        for chunk in plan.chunks:
            fh.seek(chunk.chunk_start_offset)
            raw = _read_exactly(fh, chunk.chunk_length)
            # The chunk's own header, which is what the decoder expands to. The index repeats
            # the number, and a file can make the two disagree.
            size = max(int.from_bytes(raw[25:33], "little"), len(raw))
            while pending and (len(pending) > workers or held + size > _INFLIGHT_BYTES):
                future, done = pending.popleft()
                yield future.result()
                held -= done
            decode: Callable[..., pa.RecordBatch] = native.mcap_decode_chunk
            pending.append(
                (pool.submit(decode, raw, plan.channels, columns, plan.start, plan.end), size)
            )
            held += size
        while pending:
            yield pending.popleft()[0].result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _read_exactly(fh: IO[bytes], length: int) -> bytes:
    """`length` bytes from `fh`, since an unbuffered handle may return fewer than asked."""
    data = fh.read(length)
    if len(data) == length:
        return data
    parts = [data]
    missing = length - len(data)
    while missing and (more := fh.read(missing)):
        parts.append(more)
        missing -= len(more)
    if missing:
        raise EOFError(f"the file ends {missing} bytes before a chunk its index lists")
    return b"".join(parts)


def _in_time_order(
    chunks: list[Any], batches: Iterator[pa.RecordBatch]
) -> Iterator[pa.RecordBatch]:
    """Merge each chunk's sorted messages, holding back what a later chunk may precede."""
    held: pa.RecordBatch | None = None
    # The offset of the chunk each held row came from, the tie-break between equal times.
    held_offsets = np.empty(0, dtype=np.int64)
    for i, batch in enumerate(batches):
        offsets = np.full(batch.num_rows, chunks[i].chunk_start_offset, dtype=np.int64)
        if held is not None and held.num_rows:
            batch = pa.concat_batches([held, batch])
            offsets = np.concatenate([held_offsets, offsets])
            # Stable, so rows of one chunk keep the order the decoder gave them.
            order = np.lexsort((offsets, _nanos(batch)))
            if (np.diff(order) != 1).any():
                batch = batch.take(pa.array(order))
                offsets = offsets[order]
        ready = batch.num_rows
        if i + 1 < len(chunks):
            following = chunks[i + 1]
            nanos = _nanos(batch)
            ready = int(np.searchsorted(nanos, following.message_start_time, side="left"))
            # At exactly the next chunk's start time, the earlier chunk in the file goes first.
            tied = int(np.searchsorted(nanos, following.message_start_time, side="right"))
            ready += int(
                np.searchsorted(offsets[ready:tied], following.chunk_start_offset, side="left")
            )
        if ready:
            yield batch.slice(0, ready)
        held, held_offsets = batch.slice(ready), offsets[ready:]


def _nanos(batch: pa.RecordBatch) -> np.ndarray:
    return batch.column("log_time").cast(pa.int64()).to_numpy(zero_copy_only=False)


def _coalesced(batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    """Cut long batches at the row limit and join runs of short ones."""
    small: list[pa.RecordBatch] = []
    rows = size = 0
    for batch in batches:
        nbytes = batch.get_total_buffer_size() if batch.num_rows < _ROWS_PER_BATCH else 0
        joins = batch.num_rows < _ROWS_PER_BATCH and nbytes < _COALESCE_BYTES
        if small and (
            not joins or rows + batch.num_rows > _ROWS_PER_BATCH or size + nbytes > _COALESCE_BYTES
        ):
            yield small[0] if len(small) == 1 else pa.concat_batches(small)
            small, rows, size = [], 0, 0
        if joins:
            small.append(batch)
            rows += batch.num_rows
            size += nbytes
            continue
        for at in range(0, batch.num_rows, _ROWS_PER_BATCH):
            yield batch.slice(at, _ROWS_PER_BATCH)
    if small:
        yield small[0] if len(small) == 1 else pa.concat_batches(small)
