"""The driver-side column-stat sample uses the fast row-group reader for Parquet.

`collect_source_metadata` samples a base source on the driver (distributed/UDF paths).
The naive per-file read of even the bounded 262k-row sample is ~0.8 MB/s on high-latency
object storage — measured at ~45s for one sf10 sample, which blocks the query *return*
after the distributed work is already done. `_fast_sample` reads the sample through the
coalesced, multi-thread dataset scanner instead. These tests verify it (a) reads a
splittable Parquet source, (b) returns the same rows, (c) respects the row cap, and (d)
falls back to `iter_source` for a non-splittable (in-memory) source.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.api.terminal import _metadata
from batcher.io.source import sampling

pytestmark = pytest.mark.unit


def _write_parquet(path, n_rows, row_group_size):
    tbl = pa.table({"k": list(range(n_rows)), "v": [i % 7 for i in range(n_rows)]})
    pq.write_table(tbl, path, row_group_size=row_group_size)


def test_fast_sample_reads_parquet_rowgroups(tmp_path):
    path = str(tmp_path / "t.parquet")
    _write_parquet(path, 5000, row_group_size=1000)  # 5 row groups
    src = bt.read.parquet(path)._sources[0]

    batches = _metadata._fast_sample(src)
    assert batches is not None, "a row-group Parquet source must take the fast path"
    total = sum(b.num_rows for b in batches)
    assert total == 5000
    # Same data as a direct read (order-independent multiset of k).
    got = pa.Table.from_batches(batches).column("k").to_pylist()
    assert sorted(got) == list(range(5000))


def test_fast_sample_respects_row_cap(tmp_path, monkeypatch):
    # A source larger than the cap is not read whole.
    monkeypatch.setattr(_metadata, "_STATS_SAMPLE_ROWS", 2000)
    path = str(tmp_path / "big.parquet")
    _write_parquet(path, 10000, row_group_size=1000)
    src = bt.read.parquet(path)._sources[0]

    batches = _metadata._fast_sample(src)
    assert batches is not None
    total = sum(b.num_rows for b in batches)
    assert 1900 <= total <= 2100  # about the cap, without keeping the whole source


def test_the_sample_describes_the_whole_source_and_not_its_first_rows(tmp_path, monkeypatch):
    """A table written in order taught its first rows' range, for good: the column was marked."""
    monkeypatch.setattr(_metadata, "_STATS_SAMPLE_ROWS", 2000)
    monkeypatch.setattr(sampling, "_SKETCH_WINDOW_ROWS", 8)  # 1/256 of the sample, as shipped
    path = str(tmp_path / "ordered.parquet")
    _write_parquet(path, 100_000, row_group_size=2_500)

    sample = _metadata._stats_sample(bt.read.parquet(path)._sources[0])

    k = sorted(pa.Table.from_batches(sample).column("k").to_pylist())
    assert len(k) <= 2_100
    assert k[0] < 10_000
    assert k[-1] > 90_000
    assert 35_000 < k[len(k) // 2] < 65_000


def test_the_sample_never_decodes_more_than_its_byte_cap(tmp_path, monkeypatch):
    """Few rows are kept of each batch, so the cap has to count what was read, not kept."""
    from batcher.dist.executors import scan_read

    read = []
    real = scan_read._read_split_batches

    def counted(*a, **k):
        for batch in real(*a, **k):
            read.append(batch.nbytes)
            yield batch

    monkeypatch.setattr(scan_read, "_read_split_batches", counted)
    monkeypatch.setattr(_metadata, "_STATS_SAMPLE_ROWS", 100)
    monkeypatch.setattr(_metadata, "_STATS_SAMPLE_BYTES", 200_000)
    path = str(tmp_path / "wide.parquet")
    _write_parquet(path, 100_000, row_group_size=5_000)

    sample = _metadata._stats_sample(bt.read.parquet(path)._sources[0])

    assert sum(read) < 300_000
    assert min(b.column(0)[0].as_py() for b in sample) > 5_000  # not the first row group


def test_fast_sample_falls_back_for_in_memory_source():
    src = bt.from_pydict({"k": [1, 2, 3]})._sources[0]
    # An in-memory source is not row-group-splittable → fast path declines (None),
    # and the public sampler falls back to iter_source and still returns the rows.
    assert _metadata._fast_sample(src) is None
    sample = _metadata._stats_sample(src)
    assert sum(b.num_rows for b in sample) == 3


def test_stats_sample_prefers_fast_path(tmp_path, monkeypatch):
    path = str(tmp_path / "t.parquet")
    _write_parquet(path, 3000, row_group_size=1000)
    src = bt.read.parquet(path)._sources[0]

    called = {"iter_source": False}
    real_iter = _metadata.iter_source

    def spy(*a, **k):
        called["iter_source"] = True
        return real_iter(*a, **k)

    monkeypatch.setattr(_metadata, "iter_source", spy)
    sample = _metadata._stats_sample(src)
    assert sum(b.num_rows for b in sample) == 3000
    assert not called["iter_source"], "fast path must be used, not the naive iter_source"
