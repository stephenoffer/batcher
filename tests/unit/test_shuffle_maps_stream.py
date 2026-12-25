"""A shuffle's map task reads its partition a chunk at a time, and buckets it the same way.

The sort, keyed, ASOF and disk-join maps read their whole partition, mapped all of it, then
copied it again into buckets. Each is run here with one chunk a batch and with the whole
partition as one chunk: the buckets must match row for row and in order, since arrival order
decides ties in a stable sort.
"""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.dist.executors.partition_io import folds
from batcher.dist.executors.partition_io.sort_split import RangeCut, SortSplit
from batcher.dist.executors.plan_analysis import _relabel_single_source
from batcher.dist.shuffle_io import read_ipc, write_ipc

pytestmark = pytest.mark.unit

_BATCHES = 12


def _input() -> list[pa.RecordBatch]:
    n = _BATCHES * 50
    keys = [None if i % 41 == 0 else 5 if i % 3 else i * 7 % 100 for i in range(n)]
    table = pa.table(
        {"k": pa.array(keys, pa.int64()), "s": [i % 9 for i in range(n)], "v": range(n)}
    )
    return table.to_batches(max_chunksize=50)


def _map_ir(filtered: bool = True) -> str:
    ds = bt.from_arrow(pa.Table.from_batches(_input()))
    plan = (ds.filter(bt.col("v") != 17) if filtered else ds)._plan
    return json.dumps(_relabel_single_source(plan)[0].to_ir())


@pytest.fixture(params=["rows", "no rows"])
def part(request, tmp_path) -> str:
    batches = _input() if request.param == "rows" else [_input()[0].slice(0, 0)]
    return write_ipc(batches, str(tmp_path / "part.arrow"))


def _function(task):
    return getattr(task, "_function", task)


def _by_chunk(monkeypatch, tmp_path, call):
    """`call(work_dir)` with one batch a chunk, then with one chunk for everything."""
    out = []
    for name, size in (("small", 1), ("whole", 1 << 40)):
        # `streaming_*` bind their default chunk size when defined, so bound the reader.
        real = folds._byte_chunks

        def chunks(batches, _size, real=real, size=size):
            return real(batches, size)

        with monkeypatch.context() as patch:
            patch.setattr(folds, "_byte_chunks", chunks)
            work = tmp_path / name
            work.mkdir()
            out.append(call(str(work)))
    return out


def _tables(paths) -> list[pa.Table]:
    return [pa.Table.from_batches(read_ipc(p)).combine_chunks() for p in paths]


def _cut(key: str, bounds: list, descending: bool = False) -> RangeCut:
    return RangeCut(key, bounds, len(bounds) + 1, False, descending)


_SPLITS = {
    "ranges": SortSplit(_cut("k", [20, 60])),
    "descending": SortSplit(_cut("k", [20, 60], True)),
    "one hot key": SortSplit(_cut("k", [5, 6, 60]), 1, 3),
    "hot key cut by the next": SortSplit(_cut("k", [5, 6, 60]), 1, 3, _cut("s", [3, 6])),
}


@pytest.mark.parametrize("split", _SPLITS.values(), ids=_SPLITS)
def test_the_sort_map(split, part, monkeypatch, tmp_path):
    from batcher.dist.executors import sort

    task = _function(sort._range_task)
    (small, documents), (whole, one) = _by_chunk(
        monkeypatch, tmp_path, lambda work: task(_map_ir(), split, part, work, 1, "", 4)
    )
    assert len(small) == split.n_physical
    assert _tables(small) == _tables(whole)
    assert len(documents) == len(read_ipc(part)), "one measurement a chunk"
    assert len(one) == 1


def test_the_keyed_map(part, monkeypatch, tmp_path):
    from batcher.dist.executors import keyed_shuffle

    task = _function(keyed_shuffle._map_task)
    (small, documents), (whole, _one) = _by_chunk(
        monkeypatch, tmp_path, lambda work: task(_map_ir(), ["k"], part, 3, work, 0, "", "w")
    )
    assert _tables(small) == _tables(whole)
    assert len(documents) == len(read_ipc(part))


def test_the_asof_map_and_its_extreme_rows(part, monkeypatch, tmp_path):
    from batcher.dist import executor

    task = _function(executor._asof_range_task)
    small, whole = _by_chunk(
        monkeypatch,
        tmp_path,
        lambda work: task(_map_ir(), "v", [200, 400], 3, part, work, "R", 0, "", True),
    )
    assert _tables(small[0]) == _tables(whole[0])
    assert (small[1] is None) == (whole[1] is None)
    if small[1] is not None:
        assert _tables([small[1]]) == _tables([whole[1]])


@pytest.mark.parametrize("salted", [False, True])
def test_the_disk_join_map(salted, part, monkeypatch, tmp_path):
    from batcher.dist.executors import join

    task = _function(join._join_map_task)
    hot = {"hot_keys": ("5",), "salt_count": 2} if salted else {}

    def call(work, **more):
        return task(_map_ir(), ["k"], part, 3, work, "left", 0, "", **hot, **more)

    small, whole = _by_chunk(monkeypatch, tmp_path, call)
    if salted:
        # A hot key's row may go to any of its sub-buckets: the other side is copied to all.
        rows = [
            pa.concat_tables(_tables(paths)).sort_by("v").combine_chunks()
            for paths in (small, whole)
        ]
        assert rows[0] == rows[1]
        return
    assert _tables(small) == _tables(whole)

    built, bloom = call(str(tmp_path / "small"), build_bloom=True, bloom_expected=1000)
    assert _tables(built) == _tables(whole)
    nat = engine()
    key = [b.select(["k"]) for b in read_ipc(part)]
    kept = sum(b.num_rows for b in nat.bloom_filter_batches(key, [0], bloom))
    assert kept >= sum(b.num_rows - b.column(0).null_count for b in key)


def test_the_disk_join_map_drops_rows_the_bloom_rules_out(part, monkeypatch, tmp_path):
    from batcher.dist.executors import join

    task = _function(join._join_map_task)
    only_five = pa.RecordBatch.from_pydict({"k": pa.array([5], pa.int64())})
    bloom = engine().build_key_bloom([only_five], [0], 1000)
    small, whole = _by_chunk(
        monkeypatch,
        tmp_path,
        lambda work: task(_map_ir(), ["k"], part, 3, work, "left", 0, "", bloom_bytes=bloom),
    )
    assert _tables(small) == _tables(whole)
    # The map's filter drops the row with v == 17, whose key is 5.
    want = [
        k
        for b in read_ipc(part)
        for k, v in zip(b["k"].to_pylist(), b["v"].to_pylist(), strict=True)
        if v != 17
    ]
    kept = [k for t in _tables(small) for k in t["k"].to_pylist()]
    assert kept.count(5) == want.count(5)
    assert len(kept) < len(want) or not want

    nothing = engine().build_key_bloom([only_five.slice(0, 0)], [0], 1000)
    work = tmp_path / "none"
    work.mkdir()
    assert task(_map_ir(), ["k"], part, 3, str(work), "left", 0, "", bloom_bytes=nothing) == []
