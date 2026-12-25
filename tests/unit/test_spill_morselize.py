"""The out-of-core input tap normalizes source batches to a byte target.

`iter_spill_chunks` is the single input every spill executor (aggregate / join /
sort / window) reads through. Its contract: split an over-large batch into pieces
within the target, group a run of small batches up to it, and never drop or
reorder a row. Normalizing the batch the partition phase feeds the engine at once
keeps the parallel partial's per-thread hash tables — and therefore peak memory —
bounded by a morsel (the split half), *and* keeps every chunk wide enough to fan
across all cores so throughput doesn't collapse on a fine-grained source (the
group half) — regardless of how the source happened to chunk its output.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.dist.spill import _SPILL_INPUT_CHUNK_BYTES
from batcher.dist.spill.scratch import iter_spill_chunks

pytestmark = pytest.mark.unit


class _FakeSource:
    """Minimal `Source` stand-in: replays a fixed list of batches."""

    def __init__(self, batches: list[pa.RecordBatch]) -> None:
        self._batches = batches

    def iter_batches(self, projection: list[str] | None = None):
        del projection  # replayed verbatim; projection is applied by the map sub-plan
        return iter(self._batches)


def _chunks(batches: list[pa.RecordBatch]) -> list[list[pa.RecordBatch]]:
    return list(iter_spill_chunks(_FakeSource(batches), None, None, _SPILL_INPUT_CHUNK_BYTES))


def _nbytes(chunk: list[pa.RecordBatch]) -> int:
    return sum(b.nbytes for b in chunk)


def _keys(chunks: list[list[pa.RecordBatch]]) -> list[int]:
    return pa.Table.from_batches([b for c in chunks for b in c]).column("k").to_pylist()


def _wide_batch(rows: int) -> pa.RecordBatch:
    # Two int64 columns => 16 bytes/row, so a modest row count clears the ceiling.
    return pa.record_batch({"k": list(range(rows)), "v": list(range(rows))})


def test_small_batch_passes_through_unchanged() -> None:
    b = _wide_batch(1000)  # ~16 KiB, well under the ceiling
    out = _chunks([b])
    assert len(out) == 1 and len(out[0]) == 1
    assert out[0][0] is b  # forwarded verbatim, not copied


def test_empty_batches_are_dropped() -> None:
    empty = _wide_batch(0)
    b = _wide_batch(10)
    out = _chunks([empty, b])
    assert [[b.num_rows for b in c] for c in out] == [[10]]


def test_oversized_batch_is_split_within_the_ceiling() -> None:
    rows = (_SPILL_INPUT_CHUNK_BYTES // 16) * 4 + 123  # ~4 ceilings' worth + remainder
    big = _wide_batch(rows)
    assert big.nbytes > _SPILL_INPUT_CHUNK_BYTES
    out = _chunks([big])
    assert len(out) > 1
    # Every emitted chunk is within the byte ceiling (the bounded-memory guarantee).
    assert all(_nbytes(c) <= _SPILL_INPUT_CHUNK_BYTES for c in out)


def test_split_preserves_every_row_in_order() -> None:
    rows = (_SPILL_INPUT_CHUNK_BYTES // 16) * 2 + 7
    big = _wide_batch(rows)
    out = _chunks([big])
    assert len(out) > 1
    assert _keys(out) == list(range(rows))  # no row dropped, reordered, or duplicated


def test_split_pieces_are_zero_copy_views() -> None:
    # A slice shares the parent's buffers, so re-morselizing an over-large batch adds
    # no bulk copy — only the small downstream engine outputs are fresh allocations.
    rows = (_SPILL_INPUT_CHUNK_BYTES // 16) * 2
    big = _wide_batch(rows)
    out = _chunks([big])
    parent_buf = big.column("k").buffers()[1].address
    child_buf = out[0][0].column("k").buffers()[1].address
    assert parent_buf == child_buf  # same underlying buffer, offset view


def test_many_tiny_batches_are_grouped() -> None:
    # A source that emits thousands of tiny batches must not become thousands of
    # engine dispatches: the run is grouped into a handful of full-size chunks. This
    # is the fix for the ~30x out-of-core slowdown on fine-grained streaming sources.
    tiny = [_wide_batch(64) for _ in range(4000)]  # 64 rows * 16 B = 1 KiB each
    out = _chunks(tiny)
    assert len(out) < len(tiny) // 10  # grouped into far fewer, larger chunks
    assert sum(b.num_rows for c in out for b in c) == 4000 * 64  # no row lost
    assert all(_nbytes(c) <= _SPILL_INPUT_CHUNK_BYTES for c in out)


def test_grouping_preserves_row_order_across_mixed_sizes() -> None:
    # Interleave small runs with an over-large batch: the small run must flush before
    # the split of the large one, so the global row order is preserved end to end.
    per_small = 100
    small_a = pa.record_batch({"k": list(range(per_small)), "v": list(range(per_small))})
    big_start = per_small
    big_rows = (_SPILL_INPUT_CHUNK_BYTES // 16) + 500
    big = pa.record_batch(
        {
            "k": list(range(big_start, big_start + big_rows)),
            "v": list(range(big_start, big_start + big_rows)),
        }
    )
    tail_start = big_start + big_rows
    small_b = pa.record_batch(
        {
            "k": list(range(tail_start, tail_start + per_small)),
            "v": list(range(tail_start, tail_start + per_small)),
        }
    )
    out = _chunks([small_a, big, small_b])
    assert _keys(out) == list(range(tail_start + per_small))  # contiguous, in order


@pytest.mark.parametrize("breaker", ["sort", "window"])
def test_a_partition_phase_reads_chunks_sized_from_its_budget(breaker, monkeypatch) -> None:
    """Sort and window read 8 MiB at a time whatever the memory budget.

    Each call writes one batch per bucket, so a wide fan-out spilled a few KB at a time. The
    same loop kept a TPC-H sf1000 join partitioning for four hours before the join left it.
    """
    import batcher as bt
    from batcher.config import Config, MemoryConfig, config_context
    from batcher.dist import spill_breakers
    from batcher.dist.spill.buckets import BucketWriters

    calls: list[int] = []
    real = BucketWriters.add

    def add(self, partitions):
        calls.append(sum(b.num_rows for part in partitions for b in part))
        return real(self, partitions)

    monkeypatch.setattr(BucketWriters, "add", add)
    table = pa.Table.from_batches([_wide_batch(1 << 16)] * 64)  # 64 MiB in 1 MiB batches
    ds = bt.from_arrow(table)
    memory = MemoryConfig(max_memory_bytes=1 << 30)  # so a chunk is 64 MiB
    with config_context(Config().replace(memory=memory)):
        if breaker == "sort":
            plan = ds.sort("k")._plan
            out = spill_breakers.stream_spilling_sort(plan, ds._sources, num_partitions=4)
        else:
            plan = ds.with_columns(r=bt.col("v").sum().over(partition_by="k"))._plan
            out = spill_breakers.stream_spilling_window(plan, ds._sources, num_partitions=4)
        assert sum(b.num_rows for b in out) == table.num_rows
    assert sum(calls) == table.num_rows
    assert len(calls) <= 2, f"{len(calls)} partition calls over one 64 MiB chunk"
