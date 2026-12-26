"""A `map_batches` above a sort, window, limit or join runs on the cluster, in order.

The shape was refused, and the first version that ran it kept the rows and lost their order:
a sorted intermediate was handed to the Python stage in load-balanced pieces, so `sort` came
back unsorted and a `limit` above it kept other rows. So the ordered cases here compare row
by row, and the sources are shuffled across files so that arrival order is never the answer.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col

pytest.importorskip("ray", reason="distributed path requires ray")

pytestmark = pytest.mark.integration

ROWS, FILES, KEYS = 80_000, 4, 97


def _map(ds: bt.Dataset, *, pool: bool = False, width: int = 2) -> bt.Dataset:
    """`ds` through a Python stage that adds `y`.

    The functions are local so Ray ships them by value: its workers cannot import this file.
    """

    def double(batch: pa.RecordBatch) -> pa.RecordBatch:
        v = np.asarray(batch.column("v").fill_null(-1))
        columns = {"k": batch.column("k"), "v": batch.column("v"), "y": pa.array(v * 2)}
        return pa.record_batch(columns)

    class Doubler:
        """The load-once form, which runs on an actor pool instead of tasks."""

        def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
            return double(batch)

    if pool:
        return ds.map_batches(Doubler, output_columns=["k", "v", "y"], concurrency=width)
    return ds.map_batches(double, output_columns=["k", "v", "y"])


def _two_pools(ds: bt.Dataset) -> bt.Dataset:
    """Two load-once stages of different sizes, which would otherwise run as two pools."""

    class Same:
        def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
            return batch

    return _map(ds, pool=True).map_batches(Same, output_columns=["k", "v", "y"], concurrency=1)


@pytest.fixture(scope="module")
def readings(tmp_path_factory) -> bt.Dataset:
    root = tmp_path_factory.mktemp("readings")
    v = np.random.default_rng(0).permutation(ROWS)
    # One null, so where a sort puts it is part of the comparison.
    table = pa.table({"k": pa.array(v % KEYS), "v": pa.array(v, mask=v == 5)})
    size = ROWS // FILES
    for part in range(FILES):
        rows = table.slice(part * size, size)
        pq.write_table(rows, root / f"{part}.parquet", row_group_size=5_000)
    return bt.read.parquet(str(root / "*.parquet"))


@pytest.fixture(autouse=True, params=["disk", "flight"])
def transport(request, monkeypatch):
    """Both ways a breaker hands over its result; a real cluster takes the second.

    Over Flight the sorted rows stay on the shuffle workers, which hold every core. The
    Python stage's own actors then waited for a core that only those workers could release.
    """
    from batcher.dist.executors.ray_runtime import readiness

    monkeypatch.setattr(readiness, "_may_run_elsewhere", lambda: request.param == "flight")
    return request.param


def _sorted_rows(table: pa.Table) -> list:
    """The rows in an order of their own, for a shape whose query fixes none."""
    keys = [(name, "ascending") for name in table.column_names]
    return [table.column_names, *table.sort_by(keys).to_pylist()]


ORDERED = {
    "sort": lambda ds: _map(ds.sort("v")),
    "sort_descending": lambda ds: _map(ds.sort("v", descending=True)),
    "sort_then_limit": lambda ds: _map(ds.sort("v").limit(30_000)),
    "small_top_n": lambda ds: _map(ds.sort("v").limit(50)),
    "limit_above_the_map": lambda ds: _map(ds.sort("v")).limit(1_000),
    "filter_above_the_map": lambda ds: _map(ds.sort("v")).filter(col("y") > 90_000),
    "actor_pool": lambda ds: _map(ds.sort("v"), pool=True),
    "two_pools": lambda ds: _two_pools(ds.sort("v")),
    "empty": lambda ds: _map(ds.filter(col("v") < 0).sort("v")),
    "one_row": lambda ds: _map(ds.filter(col("v") == 7).sort("v")),
}

UNORDERED = {
    "window": lambda ds: _map(
        ds.with_columns(p=bt.lag("v", 1).over(partition_by="k", order_by="v"))
    ),
    "aggregate": lambda ds: _map(ds.group_by("k").agg(v=col("v").sum())),
    "distinct": lambda ds: _map(ds.select("k", "v").distinct()),
    "join": lambda ds: _map(ds.join(bt.from_pydict({"k": list(range(50))}), on="k")),
    "map_below_the_sort_too": lambda ds: _map(_map(ds).sort("v").select("k", "v")),
    "aggregate_above_the_map": lambda ds: (
        _map(ds.sort("v")).group_by("k").agg(total=col("y").sum())
    ),
    "aggregate_above_a_pool": lambda ds: (
        _map(ds.sort("v"), pool=True).group_by("k").agg(total=col("y").sum())
    ),
    "sort_above_a_pool": lambda ds: _map(ds.sort("v"), pool=True).sort("k"),
}


@pytest.mark.parametrize("shape", ORDERED)
def test_collect_keeps_the_order_the_sort_fixed(readings, shape):
    ds = ORDERED[shape](readings)
    expected = ds.collect(distributed=False)
    got = ds.collect(distributed=True, num_workers=3)
    assert got.schema.equals(expected.schema)
    assert got.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize("shape", ORDERED)
def test_iter_batches_keeps_the_order_the_sort_fixed(readings, shape):
    ds = ORDERED[shape](readings)
    expected = ds.collect(distributed=False).to_pydict()
    batches = list(ds.iter_batches(distributed=True, num_workers=3))
    got = pa.Table.from_batches(batches).to_pydict() if batches else {c: [] for c in expected}
    assert got == expected


@pytest.mark.parametrize("shape", UNORDERED)
def test_every_terminal_agrees_with_one_node(readings, shape, tmp_path):
    ds = UNORDERED[shape](readings)
    expected = ds.collect(distributed=False)
    assert expected.num_rows
    expected = _sorted_rows(expected)
    assert _sorted_rows(ds.collect(distributed=True, num_workers=3)) == expected
    streamed = pa.Table.from_batches(ds.iter_batches(distributed=True, num_workers=3))
    assert _sorted_rows(streamed) == expected
    ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=3)
    written = bt.read.parquet(str(tmp_path / "out")).collect(distributed=False)
    assert _sorted_rows(written) == expected


def test_a_write_lays_the_files_out_in_sorted_order(readings, tmp_path):
    ds = _map(readings.sort("v"))
    ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=3)
    files = sorted((tmp_path / "out").glob("*.parquet"))
    assert len(files) > 1, "one file cannot show whether the shards were cut in order"
    got = pa.concat_tables([pq.read_table(f) for f in files])
    assert got.to_pydict() == ds.collect(distributed=False).to_pydict()


@pytest.mark.parametrize("shape", ["sort", "actor_pool"])
def test_one_worker_leaves_a_core_for_the_python_stage(readings, shape):
    """A fleet of one reserved no bundle, so nothing kept a core free of it."""
    ds = ORDERED[shape](readings)
    got = ds.collect(distributed=True, num_workers=1)
    assert got.to_pydict() == ds.collect(distributed=False).to_pydict()


def test_a_pool_whose_actors_died_is_not_waited_for(readings):
    import ray

    from batcher.dist.executors import map as dist_map

    _map(readings, pool=True).collect(distributed=True, num_workers=3)
    lost = [actor for pool in dist_map._SESSION_POOLS.values() for actor in pool]
    assert lost
    for actor in lost:
        ray.kill(actor)
    ds = ORDERED["actor_pool"](readings)
    got = ds.collect(distributed=True, num_workers=3)
    assert got.to_pydict() == ds.collect(distributed=False).to_pydict()


def test_a_sort_inside_a_resident_scope_does_not_wait_for_the_scope(readings):
    from batcher.dist.executors.map import resident_inference_pools

    with resident_inference_pools():
        _map(readings, pool=True).collect(distributed=True, num_workers=3)
        got = readings.sort("v").collect(distributed=True, num_workers=3)
    assert got.to_pydict() == readings.sort("v").collect(distributed=False).to_pydict()


@pytest.fixture
def no_waits(monkeypatch):
    """Fail when a reservation times out, which a slow machine alone does not cause."""
    from batcher.dist.executors.ray_runtime import scheduling

    waits = []
    monkeypatch.setattr(scheduling, "_report_placement_timeout", lambda *a, **_k: waits.append(a))
    yield
    assert not waits


@pytest.mark.parametrize("write", [True, False], ids=["write", "cold_pool"])
def test_a_pool_wider_than_the_cores_left_does_not_wait_for_them(
    readings, tmp_path, write, no_waits
):
    """One free core passed for room, and the pool then waited to reserve all its actors."""
    import dataclasses

    import ray

    from batcher.config import active_config, config_context

    readings.sort("v").collect(distributed=True, num_workers=3)  # starts Ray
    wide = int(ray.cluster_resources()["CPU"]) * 2
    ds = _map(readings.sort("v"), pool=True, width=wide)
    expected = ds.collect(distributed=False).to_pydict()
    cfg = active_config()
    cold = dataclasses.replace(cfg.distributed, warm_inference_pools=False)
    with config_context(dataclasses.replace(cfg, distributed=cold)):
        if write:
            ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=3)
            files = sorted((tmp_path / "out").glob("*.parquet"))
            got = pa.concat_tables([pq.read_table(f) for f in files])
        else:
            got = ds.collect(distributed=True, num_workers=3)
    assert got.to_pydict() == expected


def test_a_load_once_stage_writes_without_waiting_for_the_fleet(readings, tmp_path, no_waits):
    """Its actors state no core, which read as needing none; it waited out two 30 s timeouts."""
    ds = _map(readings.sort("v"), pool=True)
    expected = ds.collect(distributed=True, num_workers=3).to_pydict()
    ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=3)
    files = sorted((tmp_path / "out").glob("*.parquet"))
    assert pa.concat_tables([pq.read_table(f) for f in files]).to_pydict() == expected


def test_a_write_of_no_rows_keeps_the_columns(readings, tmp_path):
    out = str(tmp_path / "out")
    ORDERED["empty"](readings).write.parquet(out, distributed=True, num_workers=2)
    back = bt.read.parquet(out).collect(distributed=False)
    assert back.num_rows == 0
    assert back.column_names == ["k", "v", "y"]


def test_the_python_stage_spreads_over_the_workers(readings, tmp_path):
    """What the cluster is for: a single process running every batch would pass the rest."""
    from batcher.dist.executors.map import release_pools_blocking_tasks

    # A pool an earlier case left warm may leave room for one task at a time.
    release_pools_blocking_tasks(1e6)
    seen = str(tmp_path)

    def tag(batch: pa.RecordBatch) -> pa.RecordBatch:
        import os
        import time

        # Hold this batch until a second process has one too. A fixed sleep instead raced a
        # loaded machine's worker start-up, and the first process took every task.
        open(os.path.join(seen, str(os.getpid())), "w").close()
        deadline = time.monotonic() + 30
        while len(os.listdir(seen)) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        return pa.record_batch({"pid": pa.array([os.getpid()] * batch.num_rows)})

    ds = readings.sort("v").map_batches(tag, output_columns=["pid"])
    pids = ds.collect(distributed=True, num_workers=3).to_pydict()["pid"]
    assert len(pids) == ROWS
    assert len(set(pids)) > 1
