"""A reducer decides whether its bucket fits by what the bucket holds, not by its file sizes.

Shuffle scratch is compressed on a shared mount, and for wide columns on a local disk. A
bucket of repetitive text is then a small file that decodes to many times its budget, and a
reducer that compared file sizes loaded all of it.
"""

from __future__ import annotations

import json
import os
from collections import Counter

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.dist import spill_breakers
from batcher.dist.executors.aggregate import _combine_task
from batcher.dist.executors.join import _join_reduce_task
from batcher.dist.executors.partition_io import folds
from batcher.dist.shuffle_io import read_ipc_within
from batcher.plan.ir_specs import agg_spec_json

pytestmark = pytest.mark.unit

_ROWS = 4000
_WIDE = "x" * 500


def _write(path, batches, codec) -> str:
    options = pa.ipc.IpcWriteOptions(compression=codec)
    with (
        pa.OSFile(str(path), "wb") as sink,
        pa.ipc.new_stream(sink, batches[0].schema, options=options) as writer,
    ):
        for batch in batches:
            writer.write_batch(batch)
    return str(path)


def _side(name: str) -> list[pa.RecordBatch]:
    text = [f"{_WIDE}{i}" for i in range(_ROWS)]
    return pa.table({"k": list(range(_ROWS)), name: text}).to_batches(max_chunksize=500)


def _rows(batches) -> Counter:
    return Counter(tuple(r.values()) for b in batches for r in b.to_pylist())


@pytest.fixture
def sides(tmp_path):
    left = _write(tmp_path / "l.arrow", _side("a"), "zstd")
    right = _write(tmp_path / "r.arrow", _side("b"), "zstd")
    on_disk = os.path.getsize(left) + os.path.getsize(right)
    held = sum(b.nbytes for b in (*_side("a"), *_side("b")))
    budget = held // 4
    assert on_disk < budget, "the files alone must look as if they fit"
    return left, right, budget, held


def test_a_compressed_bucket_is_weighed_decoded(sides):
    left, right, budget, held = sides
    batches, estimate = read_ipc_within(([left], [right]), budget)
    assert batches is None
    assert held / 2 < estimate < held * 2


@pytest.mark.parametrize("budget", [0, 1 << 30])
def test_a_bucket_that_fits_is_read_once_and_whole(sides, budget):
    left, right, _budget, held = sides
    batches, size = read_ipc_within(([left], [right]), budget)
    assert [_rows(b) for b in batches] == [_rows(_side("a")), _rows(_side("b"))]
    assert held <= size < held * 1.1


def test_a_missing_file_is_an_error_not_an_empty_side(sides, tmp_path):
    left, _right, budget, _held = sides
    with pytest.raises(FileNotFoundError):
        read_ipc_within(([left], [str(tmp_path / "gone.arrow")]), budget)


def test_the_disk_join_spills_a_bucket_that_only_looks_small(sides, monkeypatch, tmp_path):
    left, right, budget, _held = sides
    joined = bt.from_arrow(pa.Table.from_batches(_side("a"))).join(
        bt.from_arrow(pa.Table.from_batches(_side("b"))), on="k"
    )
    want = _rows(joined.collect(distributed=False).to_batches())
    counts = []
    spill = spill_breakers.iter_join_paths_spilling

    def spy(*args, **kwargs):
        counts.append(args[6])
        return spill(*args, **kwargs)

    monkeypatch.setattr(spill_breakers, "iter_join_paths_spilling", spy)
    path, rows, _metrics = _join_reduce_task(
        json.dumps(joined._plan.to_ir()),
        [left],
        [right],
        str(tmp_path),
        0,
        json.dumps({"memory_budget_bytes": budget}),
    )
    assert counts and counts[0] >= 4  # sized from the decoded bytes, so each pair fits
    with pa.OSFile(path, "rb") as src:
        got = _rows(pa.ipc.open_stream(src))
    assert rows == _ROWS
    assert got == want


def _partial_files(tmp_path):
    table = pa.table({"k": [f"{_WIDE}{i}" for i in range(_ROWS)], "v": list(range(_ROWS))})
    grouped = bt.from_arrow(table).group_by("k").agg(s=bt.col("v").sum())
    gk, aj = agg_spec_json(grouped._plan)
    partials = [engine().partial_aggregate(gk, aj, [b]) for b in table.to_batches(500)]
    paths = [_write(tmp_path / f"p{i}.arrow", [p], "zstd") for i, p in enumerate(partials)]
    budget = sum(p.nbytes for p in partials) // 4
    assert sum(map(os.path.getsize, paths)) < budget
    return gk, aj, paths, budget, _rows(grouped.collect(distributed=False).to_batches())


def test_an_aggregate_stops_merging_past_its_budget(tmp_path):
    gk, aj, paths, budget, want = _partial_files(tmp_path)
    assert folds.fold_partial_files(engine(), gk, aj, paths, budget) == (None, False)
    out = folds.reduce_partial_files(engine(), gk, aj, paths, budget, str(tmp_path), None)
    assert _rows(out) == want


def test_a_combiner_leaves_a_bucket_past_its_budget_to_the_reducer(tmp_path):
    gk, aj, paths, budget, _want = _partial_files(tmp_path)
    config = json.dumps({"memory_budget_bytes": budget})
    kept = _combine_task(gk, aj, paths, str(tmp_path), "out.arrow", config)
    assert kept == paths
