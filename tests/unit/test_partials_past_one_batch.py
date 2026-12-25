"""An aggregate whose groups add up to more than one Arrow batch can hold still finishes.

A string column addresses 2 GiB, so a worker folding 100M string keys into one partial failed
with "a Utf8 column reached 2189271240 bytes". The bound is lowered here to reach that shape
with a few thousand rows.
"""

from __future__ import annotations

import json
import os
from collections import Counter

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.errors import ColumnOverflowError, RetryableShuffleError
from batcher._internal.native import engine
from batcher.dist.executors import aggregate as disk
from batcher.dist.executors.partition_io import folds
from batcher.dist.executors.plan_analysis import _relabel_single_source
from batcher.dist.shuffle_io import write_ipc
from batcher.plan.ir_specs import agg_spec_json

pytestmark = pytest.mark.unit

_ROWS = 6000
_GROUPS = 3000


def _batches() -> list[pa.RecordBatch]:
    keys = [None if i % _GROUPS == 7 else f"key-{i % _GROUPS:020d}" for i in range(_ROWS)]
    return pa.table({"k": keys, "v": list(range(_ROWS))}).to_batches(max_chunksize=500)


def _rows(batches) -> Counter:
    return Counter(tuple(r.values()) for b in batches for r in b.to_pylist())


@pytest.fixture
def spec():
    ds = bt.from_arrow(pa.Table.from_batches(_batches()))
    grouped = ds.group_by("k").agg(s=bt.col("v").sum(), m=bt.col("v").mean())
    gk, aj = agg_spec_json(grouped._plan)
    map_plan, _ = _relabel_single_source(grouped._plan.input)
    want = _rows(grouped.collect(distributed=False).to_batches())
    assert sum(want.values()) == _GROUPS
    return json.dumps(map_plan.to_ir()), gk, aj, want


def _partials(spec, monkeypatch, bound: int) -> list[pa.RecordBatch]:
    map_ir, gk, aj, _want = spec
    monkeypatch.setattr(folds, "_MAX_PARTIAL_BYTES", bound)
    return folds.streaming_partial_aggregate(
        engine(), map_ir, gk, aj, iter(_batches()), "", chunk_bytes=1
    )


def test_a_partial_past_the_bound_is_set_aside(spec, monkeypatch):
    _map_ir, gk, aj, want = spec
    partials = _partials(spec, monkeypatch, 40_000)
    assert len(partials) > 1
    assert _rows([engine().combine_finalize(gk, aj, partials)]) == want


def test_a_partial_within_the_bound_is_one_batch(spec, monkeypatch):
    assert len(_partials(spec, monkeypatch, 1 << 30)) == 1


@pytest.mark.parametrize("budget", [0, 1 << 30, 20_000])
def test_a_bucket_past_one_batch_reduces_to_several(spec, monkeypatch, tmp_path, budget):
    _map_ir, gk, aj, want = spec
    partials = _partials(spec, monkeypatch, 40_000)
    paths = [write_ipc([p], str(tmp_path / f"{i}.arrow")) for i, p in enumerate(partials)]
    out = folds.reduce_partial_files(engine(), gk, aj, paths, budget, str(tmp_path), None)
    assert len(out) > 1
    assert _rows(out) == want


@pytest.mark.parametrize("budget", [0, 20_000])
def test_a_bucket_that_fits_is_one_batch(spec, monkeypatch, tmp_path, budget):
    _map_ir, gk, aj, want = spec
    paths = [write_ipc(_partials(spec, monkeypatch, 1 << 30), str(tmp_path / "0.arrow"))]
    out = folds.reduce_partial_files(engine(), gk, aj, paths, budget, str(tmp_path), None)
    assert len(out) == 1
    assert _rows(out) == want


def test_an_empty_bucket_reduces_to_nothing(spec, tmp_path):
    _map_ir, gk, aj, _want = spec
    assert folds.reduce_partial_files(engine(), gk, aj, [], 0, str(tmp_path), None) == []


def test_the_disk_map_task_folds_a_partition_in_bounded_pieces(spec, monkeypatch, tmp_path):
    map_ir, gk, aj, want = spec
    monkeypatch.setattr(folds, "_MAX_PARTIAL_BYTES", 40_000)
    monkeypatch.setattr(folds.streaming_partial_aggregate, "__defaults__", (1, None, None))
    part = write_ipc(_batches(), str(tmp_path / "part.arrow"))
    task = getattr(disk._map_task, "_function", disk._map_task)
    paths, metrics = task(map_ir, gk, aj, part, 1, 3, str(tmp_path), 0, "")
    assert len(paths) == 3
    assert len(metrics) == len(_batches()), "one measurement a chunk"
    out = [
        b for p in paths for b in folds.reduce_partial_files(engine(), gk, aj, [p], 0, tmp_path, "")
    ]
    assert _rows(out) == want


def test_the_disk_shuffle_splits_the_bucket_and_counts_every_row(spec, monkeypatch, tmp_path):
    _map_ir, gk, aj, want = spec
    partials = _partials(spec, monkeypatch, 40_000)
    paths = [write_ipc([p], str(tmp_path / f"{i}.arrow")) for i, p in enumerate(partials)]
    assert disk._combine_task(gk, aj, paths, str(tmp_path), "c.arrow") == paths
    path, rows = disk._reduce_task(gk, aj, paths, str(tmp_path), 0)
    assert os.path.exists(path)
    with pa.OSFile(path) as src, pa.ipc.open_stream(src) as reader:
        assert _rows(reader) == want
    assert rows == sum(want.values())


def test_a_combiner_passes_on_several_partials(spec, monkeypatch, tmp_path):
    _map_ir, gk, aj, want = spec
    partials = _partials(spec, monkeypatch, 40_000)
    paths = [write_ipc([p], str(tmp_path / f"{i}.arrow")) for i, p in enumerate(partials)]
    combined = folds.combine_partial_files(engine(), gk, aj, paths)
    assert 1 < len(combined) < len(partials) * 2
    again = [write_ipc([p], str(tmp_path / f"c{i}.arrow")) for i, p in enumerate(combined)]
    out = folds.reduce_partial_files(engine(), gk, aj, again, 0, str(tmp_path), None)
    assert _rows(out) == want


class _CountingEngine:
    """The engine, adding up the bytes every `combine` is handed."""

    def __init__(self) -> None:
        self.merged = 0

    def __getattr__(self, name):
        return getattr(engine(), name)

    def combine(self, gk, aj, batches):
        self.merged += sum(folds.retained_bytes(b) for b in batches)
        return engine().combine(gk, aj, batches)


@pytest.mark.parametrize("fits", [True, False], ids=["one batch", "split"])
@pytest.mark.parametrize("fold", ["reduce", "combine"])
def test_many_small_batches_are_not_each_merged_into_the_whole(
    fold, fits, spec, monkeypatch, tmp_path
):
    """A fetched bucket is thousands of batches. Merging each into the running partial rewrote
    up to a gigabyte a time, and a reduce that takes seconds had not finished in ten minutes."""
    _map_ir, gk, aj, want = spec
    # Several partials, so a group's state arrives in more than one of the small batches.
    partials = _partials(spec, monkeypatch, 40_000)
    slices = [p.slice(i, 10) for p in partials for i in range(0, p.num_rows, 10)]
    path = write_ipc(slices, str(tmp_path / "p"))
    size = sum(folds.retained_bytes(b) for b in folds._partial_batches([path]))
    monkeypatch.setattr(folds, "_MAX_PARTIAL_BYTES", size * 4 if fits else size // 4)
    monkeypatch.setattr(folds, "_FOLD_CHUNK_BYTES", size // 50)
    nat = _CountingEngine()
    if fold == "reduce":
        out = folds.reduce_partial_files(nat, gk, aj, [path], 0, str(tmp_path), None)
    else:
        partials = folds.combine_partial_files(nat, gk, aj, [path])
        assert (len(partials) == 1) == fits
        out = [engine().combine_finalize(gk, aj, partials)]
    assert _rows(out) == want
    assert nat.merged < 12 * size


class _OverflowingSession:
    """A session whose in-memory merge overflows, holding its sources' partials on disk."""

    addr = "here"

    def __init__(self, paths, lost=()) -> None:
        self.paths, self.lost, self.published = paths, lost, {}

    def gather_combine(self, *_args, **_kwargs):
        raise ColumnOverflowError("a Utf8 column reached 2189271240 bytes")

    def gather_to_files(self, sources, work, replicas=None):
        return ([], self.lost) if self.lost else (self.paths[: len(sources)], [])

    def publish(self, ticket, batches):
        self.published[ticket] = batches


def _worker(session):
    from batcher.dist import flight_worker

    cls = flight_worker._FlightWorker.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.session, worker.id = session, 0
    worker._engine_config, worker._concurrency = "", 1
    return worker


@pytest.fixture
def overflowing(spec, monkeypatch, tmp_path):
    pytest.importorskip("ray", reason="ray not installed")
    partials = _partials(spec, monkeypatch, 40_000)
    paths = [write_ipc([p], str(tmp_path / f"{i}.arrow")) for i, p in enumerate(partials)]
    session = _OverflowingSession(paths)
    return _worker(session), session, [("w", f"t{i}") for i in range(len(paths))]


def test_every_reduce_splits_a_bucket_its_merge_cannot_hold(spec, overflowing, tmp_path):
    _map_ir, gk, aj, want = spec
    worker, session, sources = overflowing
    assert _rows(worker.combine_finalize_fetch(gk, aj, sources)) == want
    status, flat = worker.reduce_fetch(gk, aj, [addr for addr, _ticket in sources], 0)
    assert status == "ok"
    assert _rows(flat) == want

    assert worker.combine_publish(gk, aj, sources, "out") == "here"
    passed_on = session.published["out"]
    assert len(passed_on) > 1
    paths = [write_ipc([p], str(tmp_path / f"n{i}.arrow")) for i, p in enumerate(passed_on)]
    out = folds.reduce_partial_files(engine(), gk, aj, paths, 0, str(tmp_path), None)
    assert _rows(out) == want


def test_a_source_lost_while_splitting_names_its_ticket(spec, overflowing):
    _map_ir, gk, aj, _want = spec
    worker, session, sources = overflowing
    session.lost = [(1, "gone")]
    for combine in (
        lambda: worker.combine_publish(gk, aj, sources, "out"),
        lambda: worker.combine_finalize_fetch(gk, aj, sources),
    ):
        with pytest.raises(RetryableShuffleError) as failed:
            combine()
        assert failed.value.tickets == ("t1",)
