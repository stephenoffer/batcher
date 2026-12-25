"""The broadcast build side must be *measured* against its budget without being read whole.

`materialize_build_side` is the guard that makes an estimated broadcast decision safe to
act on: the planner marks a join broadcast on a byte estimate, and this re-checks the real
size before replicating it to every worker. The guard is not optional — a mis-estimated
build side replicated cluster-wide is an OOM rather than a slow query.

What it must not do is cost more than the strategy it guards. Reading the whole relation
first meant a declined broadcast paid a full single-threaded driver scan of the build side:
measured on TPC-H sf100 `lineitem join orders` over 8 workers, **10.2 s spent to learn the
answer and then discard the data**, turning an 11.7 s query into 23.5 s.

So the two properties below are a pair, and neither alone is the contract: a build side
that fits must come back byte-for-byte what the whole-relation read produced, and one that
does not must be refused *early*, without draining the source.
"""

from __future__ import annotations

import collections
import dataclasses
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.dist.executors.partition_io import source_pushdown
from batcher.dist.flight_broadcast import (
    _bounded_build_side,
    _splittable_build_reads,
    materialize_build_side,
)

pytestmark = pytest.mark.unit

_FILES = 8
_ROWS_PER_FILE = 2_000


@pytest.fixture
def parquet_dir(tmp_path):
    """A multi-file Parquet source, so it has more than one split to stop between."""
    d = tmp_path / "t"
    d.mkdir()
    for f in range(_FILES):
        base = f * _ROWS_PER_FILE
        pq.write_table(
            pa.table(
                {
                    "k": pa.array(range(base, base + _ROWS_PER_FILE), pa.int64()),
                    "v": pa.array([float(i) for i in range(_ROWS_PER_FILE)], pa.float64()),
                }
            ),
            d / f"part-{f}.parquet",
        )
    return str(d)


def _plan_and_source(uri: str):
    ds = bt.read.parquet(uri).select("k", "v")
    return ds._plan, ds._sources[0]


def test_a_build_side_that_fits_is_identical_to_the_whole_relation_read(parquet_dir):
    """Chunked execution of a row-wise plan is the same relation, in the same order.

    That equality is the whole licence for reading it a piece at a time — the plan is
    scan/filter/project, so its output over a concatenation of chunks *is* the
    concatenation of its output over each chunk.
    """
    from batcher.io.source import read_source

    plan, source = _plan_and_source(parquet_dir)
    proj, pred = source_pushdown(plan, 0)
    nat = engine()
    ir = json.dumps(plan.to_ir())

    whole = pa.Table.from_batches(nat.execute_plan(ir, [read_source(source, proj, pred)], ""))
    chunked = _bounded_build_side(nat, plan, source, proj, pred, "", budget=1 << 40)
    assert chunked is not None
    assert pa.Table.from_batches(chunked).equals(whole)
    assert whole.num_rows == _FILES * _ROWS_PER_FILE


def test_an_oversized_build_side_is_refused_without_draining_the_source(parquet_dir, monkeypatch):
    """The point of the change: refusing must not cost a full read of the relation.

    Counted in splits actually consumed rather than in wall time, because a timing on a
    2,000-row fixture would measure the harness. A budget of one byte can be answered by
    the first chunk, so anything past the first split is work the guard did not need.
    """
    import batcher.dist.executors.scan_read as scan_read

    plan, source = _plan_and_source(parquet_dir)
    proj, pred = source_pushdown(plan, 0)
    assert len(_splittable_build_reads(plan, source) or ()) > 1  # the fixture must split

    read = {"batches": 0}
    real = scan_read._read_split_batches

    def counting(*a, **k):
        for batch in real(*a, **k):
            read["batches"] += 1
            yield batch

    monkeypatch.setattr(scan_read, "_read_split_batches", counting)

    assert _bounded_build_side(engine(), plan, source, proj, pred, "", budget=1) is None
    assert read["batches"] < _FILES, f"drained {read['batches']} batches of {_FILES} splits"


def test_a_plan_with_a_breaker_is_read_whole(parquet_dir):
    """Chunking is licensed by row-wiseness, so an aggregate build side must not take it.

    `None` here means "no bounded path"; the caller then reads the relation whole, which is
    the behaviour before this existed.
    """
    ds = bt.read.parquet(parquet_dir).group_by("k").agg(n=bt.count())
    assert _splittable_build_reads(ds._plan, ds._sources[0]) is None


def test_an_unsplittable_source_is_read_whole():
    """One whole-source split cannot be read incrementally, so it keeps the plain path."""
    ds = bt.from_pydict({"k": [1, 2, 3]}).select("k")
    assert _splittable_build_reads(ds._plan, ds._sources[0]) is None


@pytest.fixture
def fleet_reads(monkeypatch):
    """The workers' read run in process, for any input size; yields the byte limits it was given."""
    from batcher.dist.executors import scan_read
    from batcher.dist.executors.aligned import hoist, run

    limits = []

    def inline(calls, held, empties, unit_cpus, slots, depth=2, max_bytes=None):
        limits.append(max_bytes)
        out = run._aligned_units_task(calls, held, empties)
        return None if sum(b.nbytes for r in out for b in r[0]) > max_bytes else out

    monkeypatch.setattr(run, "_run_units", inline)
    monkeypatch.setattr(hoist, "_NESTED_BROADCAST_BYTES", 0)
    monkeypatch.setattr(scan_read, "_SCAN_CACHE", collections.OrderedDict())
    monkeypatch.setattr(scan_read, "_SCAN_CACHE_BYTES", 0)
    return limits


def _filtered(uri: str):
    ds = bt.read.parquet(uri).filter(bt.col("v") < 100).select("k")
    return ds._plan, ds._sources[0]


def test_a_build_filtered_from_a_large_table_is_read_by_the_workers(
    parquet_dir, fleet_reads, monkeypatch
):
    """Same rows as the driver's read, and the driver reads none of the source itself."""
    from batcher.dist import flight_broadcast

    plan, source = _filtered(parquet_dir)
    proj, pred = source_pushdown(plan, 0)
    want = _bounded_build_side(engine(), plan, source, proj, pred, "", budget=1 << 40)

    def on_the_driver(*_a, **_k):
        raise AssertionError("the driver read the build side")

    monkeypatch.setattr(flight_broadcast, "_bounded_build_side", on_the_driver)
    got = materialize_build_side(engine(), plan, source, "", workers=4)
    got, want = pa.Table.from_batches(got), pa.Table.from_batches(want)
    assert got.schema == want.schema
    assert got.sort_by("k").equals(want.sort_by("k"))
    assert got.num_rows == _FILES * 100
    assert len(fleet_reads) == 1 and fleet_reads[0] > 0


def test_a_small_table_is_still_read_on_the_driver(parquet_dir, fleet_reads, monkeypatch):
    from batcher.dist.executors.aligned import hoist

    monkeypatch.setattr(hoist, "_NESTED_BROADCAST_BYTES", 1 << 30)
    plan, source = _filtered(parquet_dir)
    got = materialize_build_side(engine(), plan, source, "", workers=4)
    assert sum(b.num_rows for b in got) == _FILES * 100
    assert fleet_reads == []


def test_a_build_the_workers_find_too_large_is_refused(parquet_dir, fleet_reads, monkeypatch):
    """Past the budget the workers stop, and the driver's own bounded read declines the join."""
    from batcher.config import active_config, set_config

    before = active_config()
    set_config(
        dataclasses.replace(
            before, optimizer=dataclasses.replace(before.optimizer, broadcast_max_bytes=64)
        )
    )
    try:
        plan, source = _filtered(parquet_dir)
        assert materialize_build_side(engine(), plan, source, "", workers=4) is None
    finally:
        set_config(before)
    assert fleet_reads == [64]


def test_a_filter_that_keeps_nothing_still_has_columns(parquet_dir, fleet_reads):
    ds = bt.read.parquet(parquet_dir).filter(bt.col("v") < -1).select("k")
    got = materialize_build_side(engine(), ds._plan, ds._sources[0], "", workers=4)
    assert sum(b.num_rows for b in got) == 0
    assert got[0].schema.names == ["k"]
    assert len(fleet_reads) == 1


def test_the_workers_read_the_same_build_side_once(parquet_dir, fleet_reads, monkeypatch):
    """The driver's own read is cached, so a repeated join must not cost more by this route."""
    from batcher.dist.executors.aligned import route

    def keys(limit):
        ds = bt.read.parquet(parquet_dir).filter(bt.col("v") < limit).select("k")
        rows = materialize_build_side(engine(), ds._plan, ds._sources[0], "", workers=4)
        return sorted(pa.Table.from_batches(rows).column("k").to_pylist())

    first = keys(100)
    planned = []
    real = route.scan_plan
    monkeypatch.setattr(route, "scan_plan", lambda *a: planned.append(a) or real(*a))
    assert keys(100) == first and len(fleet_reads) == 1  # the same side, kept
    assert planned == []  # nor is its read planned, which opens every file's footer
    assert len(keys(50)) == len(first) // 2 and len(fleet_reads) == 2  # another plan, read


def test_a_rewritten_table_is_read_again(parquet_dir, fleet_reads):
    plan, source = _filtered(parquet_dir)
    before = materialize_build_side(engine(), plan, source, "", workers=4)
    path = sorted(Path(parquet_dir).glob("*.parquet"))[0]
    pq.write_table(pq.read_table(path).slice(0, 10), path)
    plan, source = _filtered(parquet_dir)
    after = materialize_build_side(engine(), plan, source, "", workers=4)
    assert len(fleet_reads) == 2
    assert sum(b.num_rows for b in after) < sum(b.num_rows for b in before)
