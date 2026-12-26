"""Distributed execution equals single-node execution.

The distributed aggregation reuses the engine's mergeable primitives across Ray
workers (disk Arrow-IPC shuffle), so its result must be identical to single-node.
These tests are the cross-machine analogue of the partition-independence invariant.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _ray_cluster import ray_session_fixture
from batcher import col, count
from batcher._internal.errors import PlanError

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")


_ray_session = ray_session_fixture(4)


def _data():
    rng = np.random.default_rng(7)
    n = 200_000
    return pa.table({"k": rng.integers(0, 30, n), "v": rng.integers(0, 100, n).astype("int64")})


def _norm(table: pa.Table) -> set:
    return {
        tuple(round(v, 6) if isinstance(v, float) else v for v in row.values())
        for row in table.to_pylist()
    }


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_list_state_aggregates(transport):
    """median + n_unique carry a per-group ListArray partial state; verify it
    survives the disk AND Flight shuffle and merges to the single-node result."""
    t = _data()

    def q(ds, **kw):
        return ds.group_by("k").agg(m=col("v").median(), nd=col("v").count_distinct()).collect(**kw)

    single = q(bt.from_arrow(t))
    distrib = q(bt.from_arrow(t), distributed=True, num_workers=4, transport=transport)
    assert _norm(single) == _norm(distrib)


def test_distributed_grouped_aggregate_matches_single_node():
    t = _data()

    def q(ds):
        return ds.group_by("k").agg(
            s=col("v").sum(), n=count(), a=col("v").mean(), hi=col("v").max()
        )

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def test_distributed_global_aggregate_matches_single_node():
    t = _data()

    def q(ds):
        return ds.group_by().agg(s=col("v").sum(), n=count(), a=col("v").mean())

    single = q(bt.from_arrow(t)).collect().to_pydict()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4).to_pydict()
    assert single == distrib


def test_distributed_with_post_aggregation_ops():
    t = _data()

    def q(ds):
        return ds.group_by("k").agg(s=col("v").sum()).sort("s", descending=True).limit(5)

    single = q(bt.from_arrow(t)).collect().to_pylist()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4).to_pylist()
    assert single == distrib  # ordered (sort+limit), must match exactly


def test_distributed_distinct_matches_single_node():
    # DISTINCT dedups across workers via the aggregate shuffle (group-by-all-cols).
    t = _data()

    def q(ds):
        return ds.select("k", "v").distinct()

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def test_distributed_distinct_with_filter_and_post_sort():
    # Filter below the DISTINCT (breaker-free input) and a sort above it (post-op).
    t = _data()

    def q(ds):
        return ds.filter(col("v") > 50).select("k").distinct().sort("k")

    single = q(bt.from_arrow(t)).collect().to_pylist()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4).to_pylist()
    assert single == distrib  # sorted → exact match


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_keyed_dedup_matches_single_node(transport):
    """A keyed dedup keeps one *whole row* per key, so the payload must match too.

    Not a group-by, and not on the aggregate shuffle: each mapper reduces its own partition
    and ships one row per key, the rows shuffle by key, and the reducer reduces again. The
    thing that could go wrong and still look right is the payload — a key set that matches
    while the surviving rows came from the wrong side of the shuffle — so the comparison is
    over whole rows, with an ordering that makes the survivor unique.
    """
    t = _data()

    def q(ds):
        return ds.distinct(["k"], keep="first", order_by="v")

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport=transport)
    assert _norm(single) == _norm(distrib)


def test_distributed_keyed_dedup_any_keeps_one_real_row_per_key():
    """`keep="any"` picks an unspecified row, so what must hold distributed is what holds
    single-node: one row per key, and every returned row really in the input."""
    t = _data()
    rows = {tuple(r.values()) for r in t.to_pylist()}
    keys = {r["k"] for r in t.to_pylist()}

    out = bt.from_arrow(t).distinct(["k"]).collect(distributed=True, num_workers=4)
    got = out.to_pylist()
    assert {r["k"] for r in got} == keys
    assert len(got) == len(keys)
    for row in got:
        assert tuple(row.values()) in rows, f"row {row} was never in the input"


def test_distributed_window_partition_aggregate_matches_single_node():
    # Whole-partition window aggregate: rows shuffle by partition key `k`, each
    # partition is computed whole on one reducer, the union equals single-node.
    t = _data()

    def q(ds):
        return ds.window(partition_by=["k"], functions={"tot": ("sum", "v"), "hi": ("max", "v")})

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def test_distributed_window_running_aggregate_matches_single_node():
    # Running (ORDER BY) window aggregate — order within each partition must be
    # intact on the reducer, which it is because the whole partition lands there.
    t = _data()

    def q(ds):
        return ds.window(
            partition_by=["k"],
            order_by=[("v", False)],
            functions={"rn": "row_number", "rs": ("sum", "v")},
        )

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_streaming_source_partitions_in_bounded_memory(transport):
    """A non-splittable streaming source distributes correctly without the driver
    materializing the whole source.

    Previously the driver did `pa.Table.from_batches(read_source(...))`, holding the
    entire source at once (driver OOM on a larger-than-RAM stream). The partitioner
    now streams `iter_source` one batch at a time; a live-batch counter in the
    factory proves the driver never holds more than a single batch concurrently, and
    the result still equals single-node.
    """
    t = _data()
    chunks = t.to_batches(max_chunksize=8_192)  # many small batches to stream
    live = 0
    peak = 0

    def factory():
        nonlocal live, peak

        def gen():
            nonlocal live, peak
            for b in chunks:
                live += 1
                peak = max(peak, live)
                yield b
                live -= 1

        return gen()

    def q(ds):
        return ds.group_by("k").agg(s=col("v").sum(), n=count())

    single = q(bt.from_arrow(t)).collect()
    distrib = q(bt.from_batches(factory, t.schema)).collect(
        distributed=True, num_workers=4, transport=transport
    )
    assert _norm(single) == _norm(distrib)
    # The disk path streams into IPC files one batch at a time; the Flight path
    # accumulates per-worker references but still pulls the source one batch at a
    # time (no whole-source Table concat). Either way the generator is never driven
    # to hold more than one batch live on the driver.
    assert peak == 1, f"driver held {peak} batches at once; expected streaming (1)"


def test_distributed_multikey_sort_matches_single_node():
    # Leading key `k` range-partitions; ties broken by `v` within each bucket.
    # Lots of ties on `k` (0..29 over 200k rows) stress the equal-value boundary.
    t = _data()

    def q(ds):
        return ds.sort("k", "v", descending=[False, True])

    single = q(bt.from_arrow(t)).collect().to_pylist()
    distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4).to_pylist()
    assert single == distrib  # globally ordered → exact, position-by-position match


def test_distributed_union_all_matches_single_node():
    # UNION ALL of two aggregated branches: each branch distributes, then concat.
    t = _data()

    def q(ds_factory):
        a = ds_factory().filter(col("v") < 50).group_by("k").agg(s=col("v").sum())
        b = ds_factory().filter(col("v") >= 50).group_by("k").agg(s=col("v").sum())
        return a.union(b)

    single = q(lambda: bt.from_arrow(t)).collect()
    distrib = q(lambda: bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def test_distributed_union_distinct_matches_single_node():
    t = _data()

    def q(ds_factory):
        a = ds_factory().select("k")
        b = ds_factory().filter(col("v") > 50).select("k")
        return a.union(b, distinct=True)

    single = q(lambda: bt.from_arrow(t)).collect()
    distrib = q(lambda: bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def _join_data():
    rng = np.random.default_rng(11)
    n = 100_000
    left = pa.table({"k": rng.integers(0, 100, n), "lv": rng.integers(0, 50, n).astype("int64")})
    right = pa.table({"k": np.arange(100), "label": [f"g{i}" for i in range(100)]})
    return bt.from_arrow(left), bt.from_arrow(right)


def _rowset(table: pa.Table) -> set:
    cols = table.column_names
    return {tuple(r[c] for c in cols) for r in table.to_pylist()}


@pytest.mark.parametrize("how", ["inner", "left", "right"])
def test_distributed_join_matches_single_node(how):
    left, right = _join_data()
    single = left.join(right, on="k", how=how).collect()
    distrib = left.join(right, on="k", how=how).collect(distributed=True, num_workers=4)
    assert _rowset(single) == _rowset(distrib)


def test_distributed_broadcast_runtime_guard_falls_back_to_shuffle(monkeypatch):
    """The planner picks broadcast from an estimate, but the distributed executor's
    runtime guard sees the materialized build side exceed the (tiny) configured
    threshold and falls back to a shuffle join — same result, no driver OOM."""
    import dataclasses

    from batcher.config import active_config, config_context
    from batcher.kyber.rules import selection

    left, right = _join_data()
    single = left.join(right, on="k").collect()
    # Planner threshold huge → it marks the join broadcast; config threshold tiny →
    # the executor's runtime guard rejects the actual build side and shuffles instead.
    monkeypatch.setattr(selection, "_broadcast_max_bytes", lambda *a: 1 << 40)
    cfg = active_config()
    guarded_cfg = cfg.replace(optimizer=dataclasses.replace(cfg.optimizer, broadcast_max_bytes=1))
    with config_context(guarded_cfg):
        guarded = left.join(right, on="k").collect(distributed=True, num_workers=4)
    assert _rowset(guarded) == _rowset(single)


@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
def test_distributed_broadcast_equals_shuffle_and_single_node(how, monkeypatch):
    # Tiny right side → the planner marks the join broadcast, so the distributed
    # run takes the no-shuffle broadcast path. Forcing the byte threshold to -1
    # makes the same query take the co-partition shuffle path. All three (broadcast
    # distributed, shuffle distributed, single-node) must produce the same rows.
    from batcher.kyber.rules import selection

    left, right = _join_data()
    single = left.join(right, on="k", how=how).collect()
    bcast = left.join(right, on="k", how=how).collect(distributed=True, num_workers=4)

    monkeypatch.setattr(selection, "_broadcast_max_bytes", lambda *a: -1)
    shuffled = left.join(right, on="k", how=how).collect(distributed=True, num_workers=4)

    assert _rowset(bcast) == _rowset(single)
    assert _rowset(shuffled) == _rowset(single)


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_iter_batches_streams_result_off_driver(transport):
    # iter_batches(distributed=True) runs the breaker with materialize=False so the
    # result stays partitioned on the workers, then streams it back one reducer bucket
    # at a time — the driver never holds the whole result. Rows must equal collect, and
    # the result comes back in multiple buckets (not one collected table).
    t = _data()
    single = bt.from_arrow(t).group_by("k").agg(s=col("v").sum(), n=count()).collect()
    batches = list(
        bt.from_arrow(t)
        .group_by("k")
        .agg(s=col("v").sum(), n=count())
        .iter_batches(distributed=True, num_workers=4, transport=transport)
    )
    got = pa.Table.from_batches(batches) if batches else single.slice(0, 0)
    assert _rowset(got) == _rowset(single)
    assert len(batches) >= 1  # streamed back per reducer bucket, not one driver table


def test_distributed_iter_batches_join_equals_collect():
    # The same streaming terminal for a distributed join (a multi-source breaker).
    left, right = _join_data()
    single = left.join(right, on="k").collect()
    batches = list(left.join(right, on="k").iter_batches(distributed=True, num_workers=4))
    got = pa.Table.from_batches(batches) if batches else single.slice(0, 0)
    assert _rowset(got) == _rowset(single)


def test_distributed_broadcast_join_correct_with_speculation_enabled():
    # The broadcast join's probe barrier now goes through `gather_with_backups`, so a
    # slow probe task can be backed up under speculation. The probe tasks are
    # deterministic (a left chunk joined against the full broadcast right), so the
    # result is identical to single-node whether or not a backup fires.
    from batcher.config import DistributedConfig

    left, right = _join_data()
    single = left.join(right, on="k").collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(speculation_max_backups=2))
    with bt.config_context(scoped):
        distrib = left.join(right, on="k").collect(distributed=True, num_workers=4)
    assert _rowset(distrib) == _rowset(single)


def test_broadcast_join_streams_left_in_chunks(cluster_tmp_path):
    """The broadcast probe streams its left side in byte-bounded chunks: with a tiny
    chunk target a multi-batch left partition spans several chunks, yet the joined output
    equals one direct join over the whole partition (bounded memory, same result)."""
    import json

    import batcher._native as nat

    from batcher.config import active_config
    from batcher.dist.executors.join import _join_reducer_ir, _stream_broadcast_join
    from batcher.dist.shuffle_io import read_ipc

    rng = np.random.default_rng(3)
    left_batches = [
        pa.record_batch(
            {"k": rng.integers(0, 20, 500).astype("int64"), "lv": rng.integers(0, 9, 500)}
        )
        for _ in range(8)
    ]
    right_batch = pa.record_batch(
        {"k": pa.array(range(20), type=pa.int64()), "label": [f"g{i}" for i in range(20)]}
    )
    join = (
        bt.from_arrow(pa.Table.from_batches(left_batches))
        .join(bt.from_arrow(pa.Table.from_batches([right_batch])), on="k")
        ._plan
    )
    left_ir = json.dumps({"op": "scan", "source_id": 0})
    join_ir = json.dumps(_join_reducer_ir(join))
    cfg = active_config().engine_config_json()

    # chunk_bytes=1 forces a chunk boundary after every batch — the eight left batches
    # stream through as eight separate probe chunks against the resident right.
    out_path = _stream_broadcast_join(
        left_ir,
        iter(left_batches),
        join_ir,
        [right_batch],
        str(cluster_tmp_path / "out.arrow"),
        cfg,
        1,
    )
    streamed = pa.Table.from_batches(read_ipc(out_path))
    direct = pa.Table.from_batches(nat.execute_plan(join_ir, [left_batches, [right_batch]], cfg))
    assert _rowset(streamed) == _rowset(direct)
    assert streamed.num_rows == direct.num_rows


@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
def test_distributed_skew_join_salting_equals_single_node(how, monkeypatch):
    # A skewed join: key 0 dominates the left (probe) side. With skew salting on, the
    # hot key's probe rows fan across reducers while its build rows are replicated to
    # all of them, so the hot key never overloads one reducer. The result must still
    # equal single-node (salting only moves work between reducers, never the relation).
    # Force the shuffle path (broadcast threshold = -1) so salting is actually exercised.
    from batcher.config import DistributedConfig
    from batcher.kyber.rules import selection

    monkeypatch.setattr(selection, "_broadcast_max_bytes", lambda *a: -1)

    rng = np.random.default_rng(7)
    # Left: key 0 is hot (1000 rows ≈ 33%); keys 1..20 are cold (100 each).
    lk = np.concatenate([np.zeros(1000, "int64"), np.repeat(np.arange(1, 21), 100)])
    left = bt.from_arrow(pa.table({"k": lk, "lv": rng.integers(0, 10, lk.size).astype("int64")}))
    # Right: key 0 has a handful of rows; keys 1..20 ~20 each.
    rk = np.concatenate([np.zeros(10, "int64"), np.repeat(np.arange(1, 21), 20)])
    right = bt.from_arrow(pa.table({"k": rk, "rv": rng.integers(0, 10, rk.size).astype("int64")}))

    single = left.join(right, on="k", how=how).collect()

    scoped = bt.Config().replace(
        distributed=DistributedConfig(skew_join_salt=4, skew_join_fraction=0.1)
    )
    with bt.config_context(scoped):
        salted = left.join(right, on="k", how=how).collect(distributed=True, num_workers=4)

    # Row COUNT, not just the row set: salting must not duplicate (or drop) rows. The
    # set comparison alone can't catch duplication when the data has repeated rows
    # (which it does here), so assert the multiset size too.
    assert single.num_rows == salted.num_rows
    assert _rowset(single) == _rowset(salted)


@pytest.mark.parametrize("keys", [["k"], ["k", "g"]])
def test_distributed_join_then_aggregate_fused(keys):
    # An aggregate grouped by (a superset of) the join key over an inner join is
    # distributed by reusing the join's co-partitioning: each reducer joins AND
    # aggregates its bucket, with no second shuffle and no full-join collection on the
    # driver. Every group shares one join-key value → it lies in one bucket → the
    # per-bucket aggregate is complete, so the union equals single-node — even for a
    # non-mergeable aggregate like median.
    fact = bt.from_arrow(
        pa.table(
            {
                "k": [1, 1, 2, 2, 3, 1, 2],
                "g": ["a", "a", "b", "b", "c", "a", "b"],
                "v": [10, 20, 30, 40, 50, 60, 70],
            }
        )
    )
    dim = bt.from_arrow(pa.table({"k": [1, 2, 3], "d": [100, 200, 300]}))

    def q():
        return (
            fact.join(dim, on="k")
            .group_by(*keys)
            .agg(s=col("v").sum(), hi=col("v").max(), med=col("v").median())
        )

    single = q().collect()
    distrib = q().collect(distributed=True, num_workers=4)
    assert _rowset(single) == _rowset(distrib)


@pytest.mark.parametrize("how", ["inner", "semi"])
def test_distributed_runtime_bloom_join_equals_single_node(how, monkeypatch):
    # A selective join: the probe (left) side ranges over 1000 keys but the build
    # (right) side has only 0..49, so a bloom over the build keys prunes ~95% of probe
    # rows before the shuffle. The result must still equal single-node — the bloom has
    # no false negatives, so pruning only drops provably-non-matching rows. Nulls in
    # the probe key (never matched by an equi-join) must also be handled.
    from batcher.config import DistributedConfig
    from batcher.kyber.rules import selection

    monkeypatch.setattr(selection, "_broadcast_max_bytes", lambda *a: -1)  # force the shuffle path

    rng = np.random.default_rng(11)
    lk = rng.integers(0, 1000, 5000).astype("int64")
    left_tbl = pa.table(
        {
            "k": pa.array([None if i % 500 == 0 else int(v) for i, v in enumerate(lk)], pa.int64()),
            "lv": pa.array(rng.integers(0, 10, lk.size).astype("int64")),
        }
    )
    keys = np.arange(50, dtype="int64")
    right_tbl = pa.table({"k": pa.array(keys), "rv": pa.array(keys)})
    left, right = bt.from_arrow(left_tbl), bt.from_arrow(right_tbl)

    single = left.join(right, on="k", how=how).collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(runtime_bloom_join=True))
    with bt.config_context(scoped):
        bloomed = left.join(right, on="k", how=how).collect(distributed=True, num_workers=4)

    assert _rowset(single) == _rowset(bloomed)


@pytest.mark.parametrize("how", ["inner", "semi"])
def test_distributed_runtime_bloom_join_multikey_equals_single_node(how, monkeypatch):
    # The runtime bloom prunes on the row-encoded *composite* key (k1, k2), not just a
    # single column. The build side covers a small region of the (k1, k2) grid; the
    # bloom drops probe rows outside it before the shuffle. Result must equal
    # single-node — multi-key membership has no false negatives either.
    from batcher.config import DistributedConfig
    from batcher.kyber.rules import selection

    monkeypatch.setattr(selection, "_broadcast_max_bytes", lambda *a: -1)  # force the shuffle path

    rng = np.random.default_rng(7)
    n = 5000
    left_tbl = pa.table(
        {
            "k1": pa.array(rng.integers(0, 100, n).astype("int64")),
            "k2": pa.array(rng.integers(0, 100, n).astype("int64")),
            "lv": pa.array(rng.integers(0, 10, n).astype("int64")),
        }
    )
    # Build side: only k1,k2 both < 10 → a 10×10 corner of the 100×100 probe grid.
    bk = np.arange(10, dtype="int64")
    g1, g2 = np.meshgrid(bk, bk)
    right_tbl = pa.table(
        {
            "k1": pa.array(g1.ravel()),
            "k2": pa.array(g2.ravel()),
            "rv": pa.array(np.arange(g1.size, dtype="int64")),
        }
    )
    left, right = bt.from_arrow(left_tbl), bt.from_arrow(right_tbl)

    single = left.join(right, on=["k1", "k2"], how=how).collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(runtime_bloom_join=True))
    with bt.config_context(scoped):
        joined = left.join(right, on=["k1", "k2"], how=how)
        bloomed = joined.collect(distributed=True, num_workers=4)

    assert _rowset(single) == _rowset(bloomed)


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_distributed_asof_by_keys_matches_single_node(direction):
    """ASOF join with `by` keys co-partitions both sides by those keys; each bucket is
    an independent nearest-`on` match, so the union equals single-node. Includes a
    left `by` group ("D") absent from the right — its rows must be emitted with null
    right columns (left-style), proving empty-right buckets are handled."""
    rng = np.random.default_rng(41)
    n = 40_000
    syms = np.array(["A", "B", "C", "D"])
    left = pa.table(
        {
            "sym": pa.array(syms[rng.integers(0, 4, n)]),
            "ts": pa.array(np.sort(rng.integers(0, 1_000_000, n)).astype("int64")),
            "price": pa.array(rng.integers(0, 100, n).astype("int64")),
        }
    )
    m = 8_000
    right = pa.table(
        {
            # No "D" on the right → "D" left rows match nothing.
            "sym": pa.array(np.array(["A", "B", "C"])[rng.integers(0, 3, m)]),
            "ts": pa.array(np.sort(rng.integers(0, 1_000_000, m)).astype("int64")),
            "bid": pa.array(rng.integers(0, 50, m).astype("int64")),
        }
    )

    def q(ds_factory):
        return ds_factory(left).join_asof(ds_factory(right), on="ts", by="sym", direction=direction)

    single = q(bt.from_arrow).collect()
    distrib = q(bt.from_arrow).collect(distributed=True, num_workers=4)
    assert _rowset(single) == _rowset(distrib)


def test_gather_with_backups_relaunches_and_wins_straggler():
    import time

    import ray

    from batcher.carbonite.resilience import SpeculationPolicy, gather_with_backups

    @ray.remote
    def _task(i: int, delay: float) -> int:
        time.sleep(delay)
        return i

    # Task 2 is a hard straggler (5 s); the rest are fast. A backup re-issues it
    # fast and the barrier takes whichever finishes first.
    refs = [_task.remote(i, 0.05 if i != 2 else 5.0) for i in range(4)]
    relaunched: list[int] = []

    def relaunch(i: int):
        relaunched.append(i)
        return _task.remote(i, 0.05)  # the backup is fast

    pol = SpeculationPolicy(max_backups=1, min_finished_frac=0.5, straggler_factor=1.5)
    out = gather_with_backups(refs, relaunch, pol, poll_seconds=0.1)
    assert out == [0, 1, 2, 3]  # correct results, in order
    assert relaunched == [2]  # only the straggler got a backup


def test_distributed_aggregate_correct_with_speculation_enabled():
    # With speculation enabled, the distributed aggregate still equals single-node
    # (backups are deterministic; the result is identical whether or not one fires).
    from batcher.config import DistributedConfig

    t = _data()
    single = bt.from_arrow(t).group_by("k").agg(s=col("v").sum(), n=count()).collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(speculation_max_backups=2))
    with bt.config_context(scoped):
        distrib = (
            bt.from_arrow(t)
            .group_by("k")
            .agg(s=col("v").sum(), n=count())
            .collect(distributed=True, num_workers=4)
        )
    assert _rowset(single) == _rowset(distrib)


def test_distributed_sort_correct_with_speculation_enabled():
    # The disk sort's sample/map/reduce barriers go through `gather_with_backups`,
    # so with speculation enabled a straggler can be backed up; the deterministic
    # tasks make the globally-sorted result identical to single-node regardless.
    from batcher.config import DistributedConfig

    t = _data()
    single = bt.from_arrow(t).sort("k", "v", descending=[False, True]).collect().to_pylist()
    scoped = bt.Config().replace(distributed=DistributedConfig(speculation_max_backups=2))
    with bt.config_context(scoped):
        distrib = (
            bt.from_arrow(t)
            .sort("k", "v", descending=[False, True])
            .collect(distributed=True, num_workers=4)
            .to_pylist()
        )
    assert single == distrib  # globally ordered → exact, position-by-position


def test_distributed_window_correct_with_speculation_enabled():
    # Same for the disk window shuffle: its map/reduce barriers are backed up under
    # speculation, and each whole partition still lands on one reducer → identical.
    from batcher.config import DistributedConfig

    t = _data()

    def q(ds):
        return ds.window(partition_by=["k"], functions={"tot": ("sum", "v"), "hi": ("max", "v")})

    single = q(bt.from_arrow(t)).collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(speculation_max_backups=2))
    with bt.config_context(scoped):
        distrib = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4)
    assert _norm(single) == _norm(distrib)


def test_distributed_map_batches_matches_single_node():
    # Distributed batch-inference pipeline: read -> filter -> map_batches(model).
    import numpy as np

    def embed(batch: pa.RecordBatch) -> pa.RecordBatch:
        x = np.asarray(batch.column("x"))
        y = np.asarray(batch.column("y"))
        return batch.append_column("emb", pa.array((x * 0.5 + y).astype("float64")))

    n = 100_000
    t = pa.table({"x": np.arange(n) % 500, "y": (np.arange(n) % 7).astype("int64")})

    def pipe(ds):
        return ds.filter(col("x") >= 250).map_batches(
            embed, batch_size=20_000, output_columns=["x", "y", "emb"]
        )

    single = pipe(bt.from_arrow(t)).collect()
    distrib = pipe(bt.from_arrow(t)).collect(distributed=True, num_workers=4)

    def multiset(tb):
        c = tb.column_names
        return sorted(tuple(r[k] for k in c) for r in tb.to_pylist())

    assert single.num_rows == distrib.num_rows
    assert multiset(single) == multiset(distrib)


def test_a_distributed_udf_learns_the_cores_it_used(cluster_tmp_path, monkeypatch):
    """Three runs of a UDF that waits, and the fourth reserves less; one that computes does not.

    Nothing recorded what a map task used, so the reservation was the planned one for ever.
    """
    import time

    import pyarrow.parquet as pq

    from batcher.api.orchestration.sizing import distributed_hardware
    from batcher.dist.adaptive_sizing import sizing
    from batcher.dist.executors.map import _learned_weight_factor
    from batcher.metadata.hardware_scope import planning_for

    def waits(batch: pa.RecordBatch) -> pa.RecordBatch:
        time.sleep(0.5)
        return batch

    def computes(batch: pa.RecordBatch) -> pa.RecordBatch:
        until = time.thread_time() + 0.5
        while time.thread_time() < until:
            pass
        return batch

    # A stage run on a contended machine teaches nothing, which `test_dist_adaptive_sizing.py`
    # covers. Whether this machine is contended is not what is under test.
    monkeypatch.setattr(sizing, "oversubscribed", lambda rows: False)
    for i in range(4):
        rows = pa.table({"x": range(i * 100, i * 100 + 100)})
        pq.write_table(rows, cluster_tmp_path / f"{i}.parquet")

    plans = {}
    for fn in (waits, computes):
        ds = bt.read.parquet(str(cluster_tmp_path)).map_batches(fn, output_columns=["x"])
        for _ in range(4):
            out = ds.collect(distributed=True, num_workers=4)
            assert sorted(out.to_pydict()["x"]) == list(range(400))
        plans[fn.__name__] = ds._plan

    with planning_for(distributed_hardware().fingerprint):
        assert _learned_weight_factor(plans["waits"]) == sizing._CPU_FACTOR_LO
        # One busy thread is also at the floor on a node that plans sixteen cores a task, so
        # the two are told apart with the floor lifted.
        monkeypatch.setattr(sizing, "_CPU_FACTOR_LO", 0.0)
        factors = {name: _learned_weight_factor(plan) for name, plan in plans.items()}
    assert factors["computes"] > 4 * factors["waits"], factors


def test_distributed_falls_back_for_unsupported_shape():
    # A plain filter/project has no shuffle breaker → single-node fallback path.
    t = pa.table({"a": [1, 2, 3, 4]})
    out = bt.from_arrow(t).filter(col("a") > 1).select("a").collect(distributed=True, num_workers=4)
    assert out.to_pydict() == {"a": [2, 3, 4]}


# --- Arrow Flight transport (network shuffle, object store bypassed) ----------


def test_flight_grouped_aggregate_matches_single_node():
    t = _data()

    def q(ds):
        return ds.group_by("k").agg(s=col("v").sum(), n=count(), a=col("v").mean())

    single = q(bt.from_arrow(t)).collect()
    flight = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight")
    assert _norm(single) == _norm(flight)


def test_flight_global_aggregate_matches_single_node():
    t = _data()

    def q(ds):
        return ds.group_by().agg(s=col("v").sum(), n=count())

    single = q(bt.from_arrow(t)).collect().to_pydict()
    flight = (
        q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight").to_pydict()
    )
    assert single == flight


@pytest.mark.parametrize("how", ["inner", "left", "right"])
def test_flight_join_matches_single_node(how):
    left, right = _join_data()
    single = left.join(right, on="k", how=how).collect()
    flight = left.join(right, on="k", how=how).collect(
        distributed=True, num_workers=4, transport="flight"
    )
    assert _rowset(single) == _rowset(flight)


def test_flight_splittable_source_matches_single_node(cluster_tmp_path):
    """A splittable source (Parquet row-groups) over the Flight path is shared-nothing:
    each worker gets a split-manifest as a Ray arg and reads its row-groups directly —
    no driver-local work_dir. (Also guards the path where the old code read a manifest
    as if it were an IPC file.)"""
    import pyarrow.parquet as pq

    rng = np.random.default_rng(33)
    n = 100_000
    t = pa.table(
        {"k": rng.integers(0, 40, n).astype("int64"), "v": rng.integers(0, 100, n).astype("int64")}
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=10_000)  # 10 row-groups → 10 splits

    def q(ds):
        return ds.group_by("k").agg(s=col("v").sum(), n=count())

    single = q(bt.read.parquet(path)).collect(distributed=False)
    flight = q(bt.read.parquet(path)).collect(distributed=True, num_workers=4, transport="flight")
    assert _norm(single) == _norm(flight)


def _spy_distributed_map(monkeypatch) -> list:
    """Record each `_distributed_map` invocation (the parallel fan-out path)."""
    import batcher.dist.executors.map as map_mod

    calls: list = []
    real = map_mod._distributed_map

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(map_mod, "_distributed_map", spy)
    return calls


def test_distributed_breaker_free_scan_fans_out_over_splits(cluster_tmp_path, monkeypatch):
    # A breaker-free scan/filter/project over a SPLITTABLE source distributes: each
    # worker reads its own row-groups in parallel (the distributed-scan case) instead of
    # one node reading the whole source. Result must equal single-node, and the parallel
    # path must actually be taken (`_distributed_map` invoked).
    import pyarrow.parquet as pq

    rng = np.random.default_rng(11)
    n = 80_000
    t = pa.table(
        {
            "k": rng.integers(0, 1000, n).astype("int64"),
            "v": rng.integers(0, 100, n).astype("int64"),
        }
    )
    path = str(cluster_tmp_path / "scan.parquet")
    pq.write_table(t, path, row_group_size=10_000)  # 8 row-groups → splittable

    def q(ds):
        return ds.filter(col("v") >= 50).select("k", "v")

    single = q(bt.read.parquet(path)).collect(distributed=False)
    calls = _spy_distributed_map(monkeypatch)
    distrib = q(bt.read.parquet(path)).collect(distributed=True, num_workers=4)
    assert calls == [1]  # the breaker-free splittable scan fanned out, not single-node
    assert _rowset(distrib) == _rowset(single)


def test_distributed_breaker_free_in_memory_stays_single_node(monkeypatch):
    # An in-memory source is NOT shipped to workers for a breaker-free pipeline — that
    # would cost more than the parallel CPU saves — so it stays single-node. Result is
    # still correct; only the routing differs.
    t = _data()
    calls = _spy_distributed_map(monkeypatch)
    got = (
        bt.from_arrow(t)
        .filter(col("v") >= 50)
        .select("k", "v")
        .collect(distributed=True, num_workers=4)
    )
    assert calls == []  # in-memory stayed single-node (no fan-out)
    single = bt.from_arrow(t).filter(col("v") >= 50).select("k", "v").collect()
    assert _rowset(got) == _rowset(single)


def test_distributed_iter_batches_scan_streams_off_driver(cluster_tmp_path):
    # iter_batches(distributed=True) over a breaker-free splittable scan fans the read
    # out across workers AND streams each worker's output back one partition at a time —
    # the driver never holds the whole scan result. Rows must equal collect, and the
    # result comes back in multiple partition-sized batches (not one collected table).
    import pyarrow.parquet as pq

    rng = np.random.default_rng(5)
    n = 80_000
    t = pa.table(
        {
            "k": rng.integers(0, 1000, n).astype("int64"),
            "v": rng.integers(0, 100, n).astype("int64"),
        }
    )
    path = str(cluster_tmp_path / "scan.parquet")
    pq.write_table(t, path, row_group_size=10_000)  # 8 row-groups → splittable

    def q(ds):
        return ds.filter(col("v") >= 50).select("k", "v")

    single = q(bt.read.parquet(path)).collect(distributed=False)
    batches = list(q(bt.read.parquet(path)).iter_batches(distributed=True, num_workers=4))
    got = pa.Table.from_batches(batches) if batches else single.slice(0, 0)
    assert _rowset(got) == _rowset(single)
    assert len(batches) >= 2  # streamed back per partition, not one driver table


def test_locality_aware_scheduling_equals_single_node():
    # Locality-aware reducer placement hosts each reducer where its bucket concentrates,
    # so its fetches become same-node hits. It is RESULT-PRESERVING — which actor runs a
    # reducer never changes the output — so the aggregate must equal single-node whether
    # placement is on or off, which is what this asserts. On a single-node test cluster
    # the decision itself short-circuits (every fetch is already same-node, so there is
    # nothing to place); the decision is covered directly, on a multi-node fleet, by
    # `tests/unit/test_reducer_host_locality.py`.
    from batcher.config import DistributedConfig

    t = _data()
    single = bt.from_arrow(t).group_by("k").agg(s=col("v").sum(), n=count()).collect()
    scoped = bt.Config().replace(distributed=DistributedConfig(locality_aware_scheduling=True))
    with bt.config_context(scoped):
        distrib = (
            bt.from_arrow(t)
            .group_by("k")
            .agg(s=col("v").sum(), n=count())
            .collect(distributed=True, num_workers=4, transport="flight")
        )
    assert _norm(single) == _norm(distrib)


def test_flight_distinct_matches_single_node():
    """DISTINCT over the Flight (Carbonite) aggregate shuffle equals single-node."""
    t = _data()

    def q(ds):
        return ds.select("k").distinct()

    single = q(bt.from_arrow(t)).collect()
    flight = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight")
    assert _norm(single) == _norm(flight)


def test_flight_window_matches_single_node():
    """A window partitioned by a column, hash-shuffled over Flight, equals single-node."""
    t = _data()

    def q(ds):
        return ds.window(partition_by=["k"], functions={"s": ("sum", "v"), "c": ("count", "v")})

    single = q(bt.from_arrow(t)).collect()
    flight = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight")
    assert _norm(single) == _norm(flight)


# --- distributed sort (range-partitioned) ------------------------------------


@pytest.mark.parametrize("descending", [False, True])
def test_distributed_sort_matches_single_node(descending):
    rng = np.random.default_rng(13)
    t = pa.table(
        {
            "k": rng.integers(0, 100000, 80000).astype("int64"),
            "v": rng.integers(0, 100, 80000).astype("int64"),
        }
    )
    distrib = (
        bt.from_arrow(t).sort("k", descending=descending).collect(distributed=True, num_workers=4)
    )
    single = bt.from_arrow(t).sort("k", descending=descending).collect()
    assert distrib.column("k").to_pylist() == single.column("k").to_pylist()
    assert _norm(distrib) == _norm(single)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_first", [False, True])
def test_flight_sort_matches_single_node(descending, nulls_first):
    """The Flight range-sort (sketch-sampled boundaries, no driver materialization)
    equals single-node for every desc/nulls ordering — including real Arrow nulls,
    which must land at the correct end of the *post-`desc`* concatenation."""
    rng = np.random.default_rng(21)
    n = 80_000
    keys = rng.integers(0, 100_000, n).astype("int64")
    t = pa.table(
        {
            "k": pa.array(keys, mask=rng.random(n) < 0.05),
            "v": pa.array(rng.integers(0, 100, n).astype("int64")),
        }
    )
    single = bt.from_arrow(t).sort("k", descending=descending, nulls_first=nulls_first).collect()
    flight = (
        bt.from_arrow(t)
        .sort("k", descending=descending, nulls_first=nulls_first)
        .collect(distributed=True, num_workers=4, transport="flight")
    )
    assert single.column("k").to_pylist() == flight.column("k").to_pylist()


def test_flight_sort_skewed_keys_match_single_node():
    """A heavily skewed leading key (90% one value) still sorts correctly over Flight —
    boundary imbalance affects only balance, never the result."""
    rng = np.random.default_rng(22)
    n = 80_000
    keys = np.where(rng.random(n) < 0.9, 5, rng.integers(0, 100_000, n)).astype("int64")
    t = pa.table({"k": keys, "v": rng.integers(0, 100, n).astype("int64")})
    single = bt.from_arrow(t).sort("k").collect()
    flight = bt.from_arrow(t).sort("k").collect(distributed=True, num_workers=4, transport="flight")
    assert single.column("k").to_pylist() == flight.column("k").to_pylist()


@pytest.mark.parametrize("descending", [False, True])
def test_flight_sort_reads_every_range_bucket_not_just_the_first_workers(monkeypatch, descending):
    """Regression: the driver concatenated `workers` buckets, not `n_buckets`.

    `row_shuffle_reducer_count` treats the worker count as a *floor* and raises the bucket
    count to fit the shuffle's rows, so the two are equal only for a small one. The Flight
    sort's final concatenation walked
    `range(workers)` and therefore skipped every range bucket past the worker count, returning
    a short result with no error — and only after the shape had run once, which is why a cold
    suite never saw it. The disk sort has always walked `n_buckets`.

    Forcing more buckets than workers is what reproduces it; nothing else about the sort
    changes, so a correct driver returns every row in key order either way.
    """
    from batcher.dist import flight_sort as fs

    monkeypatch.setattr(fs, "shuffle_partitions", lambda w: 2 * w)

    rng = np.random.default_rng(31)
    n = 60_000
    t = pa.table(
        {
            "k": rng.integers(0, 1_000_000, n).astype("int64"),
            "v": rng.integers(0, 100, n).astype("int64"),
        }
    )
    single = bt.from_arrow(t).sort("k", descending=descending).collect()
    flight = (
        bt.from_arrow(t)
        .sort("k", descending=descending)
        .collect(distributed=True, num_workers=4, transport="flight")
    )
    assert flight.num_rows == single.num_rows, "range buckets past the worker count were dropped"
    assert flight.column("k").to_pylist() == single.column("k").to_pylist()


def test_distributed_sort_top_n():
    rng = np.random.default_rng(14)
    t = pa.table(
        {
            "k": rng.integers(0, 100000, 50000).astype("int64"),
            "v": rng.integers(0, 100, 50000).astype("int64"),
        }
    )
    distrib = (
        bt.from_arrow(t)
        .sort("k", descending=True)
        .limit(15)
        .collect(distributed=True, num_workers=4)
    )
    single = bt.from_arrow(t).sort("k", descending=True).limit(15).collect()
    assert distrib.column("k").to_pylist() == single.column("k").to_pylist()


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_first", [False, True])
def test_distributed_disk_sort_nulls_match_single_node(descending, nulls_first):
    """The disk range-sort routes real Arrow nulls to the correct end of the
    *post-`desc`* concatenation, exactly like single-node — the shared `bucketize`
    null-bucket logic the Flight path uses now also backs the disk path."""
    rng = np.random.default_rng(23)
    n = 80_000
    keys = rng.integers(0, 100_000, n).astype("int64")
    t = pa.table(
        {
            "k": pa.array(keys, mask=rng.random(n) < 0.05),
            "v": pa.array(rng.integers(0, 100, n).astype("int64")),
        }
    )
    single = bt.from_arrow(t).sort("k", descending=descending, nulls_first=nulls_first).collect()
    distrib = (
        bt.from_arrow(t)
        .sort("k", descending=descending, nulls_first=nulls_first)
        .collect(distributed=True, num_workers=4)
    )
    assert single.column("k").to_pylist() == distrib.column("k").to_pylist()


def test_distributed_disk_sort_never_reads_full_source_on_driver(cluster_tmp_path, monkeypatch):
    """The disk sort samples boundaries from per-worker KLL sketches, so a splittable
    source's rows are read only inside the worker tasks — never materialized on the
    driver. Spy on the driver-side `read_source` to prove it is never called."""
    import pyarrow.parquet as pq

    from batcher.io import source as source_mod

    rng = np.random.default_rng(34)
    n = 100_000
    t = pa.table(
        {
            "k": rng.integers(0, 100_000, n).astype("int64"),
            "v": rng.integers(0, 100, n).astype("int64"),
        }
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=10_000)  # 10 row-groups → splittable

    # The driver-side eager read path goes through `read_source`; the splittable
    # sketch-sampling path never touches it. Spy on it (call-time import resolves to
    # this patched attribute) to prove the driver never materializes the source.
    calls: list = []
    real_read = source_mod.read_source
    monkeypatch.setattr(
        source_mod, "read_source", lambda *a, **k: calls.append(1) or real_read(*a, **k)
    )

    single = bt.read.parquet(path).sort("k").collect(distributed=False)
    distrib = bt.read.parquet(path).sort("k").collect(distributed=True, num_workers=4)
    assert single.column("k").to_pylist() == distrib.column("k").to_pylist()
    assert not calls, "driver read the full source instead of sketch-sampling per worker"


def test_flight_shuffle_correct_under_tight_credit_window():
    """The Flight shuffle result is identical no matter how tight the credit window.

    Forcing a window of 1 (strict lock-step backpressure) through Carbonite's config
    exercises the credit-governed reducer<-mapper channels at their tightest; the
    distributed aggregate and join must still equal the single-node result. This is
    the end-to-end proof that credit flow control bounds memory without changing
    semantics."""
    from batcher.config import Config, FlowControlConfig, config_context

    t = _data()
    with config_context(Config().replace(flow_control=FlowControlConfig(default_credits=1))):

        def agg(ds):
            return ds.group_by("k").agg(s=col("v").sum(), n=count())

        single = agg(bt.from_arrow(t)).collect()
        distrib = agg(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight")
        assert _norm(single) == _norm(distrib)


def test_flight_adaptive_credits_match_single_node():
    """AIMD adaptive shuffle credits (window grows/shrinks with memory pressure)
    must not change the result — flow control bounds memory, never semantics."""
    from batcher.config import Config, DistributedConfig, config_context

    t = _data()

    def q(ds):
        return ds.group_by("k").agg(s=col("v").sum(), n=count())

    single = q(bt.from_arrow(t)).collect(distributed=False)
    with config_context(Config().replace(distributed=DistributedConfig(adaptive_credits=True))):
        adaptive = q(bt.from_arrow(t)).collect(distributed=True, num_workers=4, transport="flight")
    assert _norm(single) == _norm(adaptive)


def test_distributed_honors_engine_config_from_context():
    """A non-default `ExecutionConfig.morsel_rows` set via `config_context` flows
    through the driver into every Ray worker's `execute_plan` (it can't read the
    driver's context itself). A tiny morsel forces many morsels per worker — the
    aggregate, join, and sort paths must still equal the single-node result, proving
    the engine-config threading works end-to-end without changing semantics."""
    from batcher.config import Config, ExecutionConfig, config_context

    tiny = Config().replace(execution=ExecutionConfig(morsel_rows=512))
    with config_context(tiny):
        t = _data()
        agg_single = bt.from_arrow(t).group_by("k").agg(s=col("v").sum(), n=count()).collect()
        agg_dist = (
            bt.from_arrow(t)
            .group_by("k")
            .agg(s=col("v").sum(), n=count())
            .collect(distributed=True, num_workers=4)
        )
        assert _norm(agg_single) == _norm(agg_dist)

        left, right = _join_data()
        join_single = left.join(right, on="k", how="inner").collect()
        join_dist = left.join(right, on="k", how="inner").collect(distributed=True, num_workers=4)
        assert _rowset(join_single) == _rowset(join_dist)

        sort_single = bt.from_arrow(t).sort("k", "v").collect().to_pylist()
        sort_dist = (
            bt.from_arrow(t).sort("k", "v").collect(distributed=True, num_workers=4).to_pylist()
        )
        assert sort_single == sort_dist


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_limit_matches_single_node(cluster_tmp_path, transport):
    """A bare `LIMIT`/`head` over a splittable source distributes, and returns *exactly*
    the rows single-node returns — same values, same order, same schema.

    Each worker keeps only its own first `offset + n` rows and the driver re-slices the
    index-ordered concatenation, so only `workers x (offset + n)` rows reach the driver.
    Before this path existed, `df.limit(10)` on Parquet raised `PlanError`.
    """
    import pyarrow.parquet as pq

    n = 50_000
    t = pa.table({"i": np.arange(n, dtype="int64"), "v": (np.arange(n) % 97).astype("int64")})
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=5_000)  # 10 row-groups → 10 splits

    cases = [
        lambda ds: ds.limit(10),
        lambda ds: ds.limit(1),
        lambda ds: ds.limit(12_345),
        lambda ds: ds.limit(0),
        lambda ds: ds.limit(10, offset=25),
        lambda ds: ds.filter(col("v") > 50).limit(10),
        lambda ds: ds.select("i").limit(7),
        lambda ds: ds.limit(999_999),  # more than the source holds
    ]
    for q in cases:
        single = q(bt.read.parquet(path)).collect(distributed=False)
        dist = q(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema
        assert single.to_pydict() == dist.to_pydict()  # ordered: the same first-k rows


def test_distributed_bare_scan_keeps_source_order(cluster_tmp_path):
    """A breaker-free distributed scan returns the source's rows in the source's order.

    `limit(n)` past the row count is dropped by Kyber and lands here, so this is the same
    guarantee the ordered `LIMIT` path gives, reached without a `Limit` in the plan. Compared
    element-wise: the claim is the order, and a multiset comparison would hold for any
    interleaving of the workers' outputs -- which is exactly what the defect returned.
    """
    import pyarrow.parquet as pq

    n = 50_000
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(pa.table({"i": np.arange(n, dtype="int64")}), path, row_group_size=5_000)
    for q in (lambda ds: ds, lambda ds: ds.filter(col("i") % 3 == 0).select("i")):
        single = q(bt.read.parquet(path)).collect(distributed=False).column("i").to_pylist()
        dist = q(bt.read.parquet(path)).collect(distributed=True, num_workers=4)
        assert dist.column("i").to_pylist() == single


def test_distributed_empty_limit_result_keeps_its_schema(cluster_tmp_path):
    """A filter that matches nothing, then a limit, yields zero batches — the result must
    still carry the real column types (not null placeholders), identically on one node and
    many. Otherwise a downstream concat / write_parquet breaks only on the empty case."""
    import pyarrow.parquet as pq

    n = 10_000
    t = pa.table({"i": np.arange(n, dtype="int64"), "s": ["x"] * n})
    path = str(cluster_tmp_path / "e.parquet")
    pq.write_table(t, path, row_group_size=1_000)

    def q(ds):
        return ds.filter(col("i") > 10**9).limit(5)

    single = q(bt.read.parquet(path)).collect(distributed=False)
    dist = q(bt.read.parquet(path)).collect(distributed=True, num_workers=4, transport="disk")

    assert single.num_rows == 0 and dist.num_rows == 0
    assert single.schema == dist.schema
    assert [str(f.type) for f in single.schema] == ["int64", "string"]


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_multi_table_join_matches_single_node(cluster_tmp_path, transport):
    """Star/snowflake joins (3 and 4 tables) distribute and equal the single-node result.

    The one-shot dispatcher co-partitions exactly two sources per join, so a join whose
    operand is itself a join has no single-shot path; `resolve_adaptive` routes these to the
    staged executor instead of raising. Previously `a.join(b).join(c)` raised `PlanError` on
    any Parquet source — the canonical analytics shape.
    """
    import pyarrow.parquet as pq

    rng = np.random.default_rng(11)
    n = 30_000
    fact = pa.table(
        {"k": rng.integers(0, 40, n).astype("int64"), "v": rng.integers(0, 100, n).astype("int64")}
    )
    d1 = pa.table({"k": np.arange(40, dtype="int64"), "d1": (np.arange(40) % 7).astype("int64")})
    d2 = pa.table({"d1": np.arange(7, dtype="int64"), "d2": (np.arange(7) % 3).astype("int64")})
    d3 = pa.table({"d2": np.arange(3, dtype="int64"), "label": [f"g{i}" for i in range(3)]})
    paths = []
    for name, tbl, rg in [("f", fact, 3_000), ("d1", d1, 5), ("d2", d2, 2), ("d3", d3, 1)]:
        p = str(cluster_tmp_path / f"{name}.parquet")
        pq.write_table(tbl, p, row_group_size=rg)
        paths.append(p)
    pf, p1, p2, p3 = paths

    def read():
        return (bt.read.parquet(pf), bt.read.parquet(p1), bt.read.parquet(p2), bt.read.parquet(p3))

    def three(f, a, b, _c):
        return f.join(a, on="k").join(b, on="d1")

    def four(f, a, b, c):
        return f.join(a, on="k").join(b, on="d1").join(c, on="d2")

    def agg_over_four(f, a, b, c):
        return four(f, a, b, c).group_by("label").agg(s=col("v").sum())

    for build in (three, four, agg_over_four):
        single = build(*read()).collect(distributed=False)
        dist = build(*read()).collect(distributed=True, num_workers=4, transport=transport)
        assert single.schema == dist.schema
        assert _norm(single) == _norm(dist)


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_aggregate_over_join_grouped_by_non_key(cluster_tmp_path, transport):
    """An aggregate over a join grouped by a column that is NOT the join key.

    The Flight path folds the partial aggregate into the join's reducers; the disk path has
    no such fold and used to raise rather than collect the whole join to the driver. It now
    stages: distributed join (kept partitioned) → distributed aggregate over it.
    """
    import pyarrow.parquet as pq

    rng = np.random.default_rng(5)
    n = 40_000
    fact = pa.table(
        {"k": rng.integers(0, 50, n).astype("int64"), "v": rng.integers(0, 100, n).astype("int64")}
    )
    dim = pa.table({"k": np.arange(50, dtype="int64"), "grp": (np.arange(50) % 6).astype("int64")})
    pf = str(cluster_tmp_path / "f.parquet")
    pd_ = str(cluster_tmp_path / "d.parquet")
    pq.write_table(fact, pf, row_group_size=4_000)
    pq.write_table(dim, pd_, row_group_size=10)

    def q(f, d):
        return f.join(d, on="k").group_by("grp").agg(s=col("v").sum(), n=count())

    single = q(bt.read.parquet(pf), bt.read.parquet(pd_)).collect(distributed=False)
    dist = q(bt.read.parquet(pf), bt.read.parquet(pd_)).collect(
        distributed=True, num_workers=4, transport=transport
    )
    assert _norm(single) == _norm(dist)


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_empty_results_keep_their_types(cluster_tmp_path, transport):
    """A filter matching nothing must give the same SCHEMA distributed as single-node.

    A zero-row result still has types. Fabricating `null`-typed placeholder columns made
    `distributed == single-node` false for every empty result, and any downstream concat /
    write_parquet / typed projection then broke only on the empty case. The `distinct` shape
    additionally crashed: a zero-row table has no Arrow batches (pyarrow drops empty chunks)
    and the post-operator replay built an `InMemorySource` from that empty list.
    """
    import pyarrow.parquet as pq

    n = 20_000
    fact = pa.table(
        {"k": (np.arange(n) % 50).astype("int64"), "v": (np.arange(n) % 97).astype("int64")}
    )
    dim = pa.table({"k": np.arange(50, dtype="int64"), "lbl": [f"g{i}" for i in range(50)]})
    pf, pd_ = str(cluster_tmp_path / "f.parquet"), str(cluster_tmp_path / "d.parquet")
    pq.write_table(fact, pf, row_group_size=2_000)
    pq.write_table(dim, pd_, row_group_size=10)

    never = col("v") > 10**9
    shapes = {
        "aggregate": lambda **k: (
            bt.read.parquet(pf)
            .filter(never)
            .group_by("k")
            .agg(s=col("v").sum(), n=count())
            .collect(**k)
        ),
        "join": lambda **k: (
            bt.read.parquet(pf)
            .filter(col("k") > 10**9)
            .join(bt.read.parquet(pd_), on="k")
            .collect(**k)
        ),
        "distinct": lambda **k: (
            bt.read.parquet(pf).filter(never).select("k").distinct().collect(**k)
        ),
    }
    for name, q in shapes.items():
        single = q(distributed=False)
        dist = q(distributed=True, num_workers=4, transport=transport)
        assert single.num_rows == 0 and dist.num_rows == 0, name
        assert single.schema == dist.schema, f"{name}: {single.schema} != {dist.schema}"
        assert all(str(f.type) != "null" for f in dist.schema), name


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_sort_by_computed_key_matches_single_node(cluster_tmp_path, transport):
    """`ORDER BY <expression>` distributes by hoisting the key into a hidden column.

    The range partitioner splits on the leading key's *values*, so it needs a column;
    `df.sort(col("a") + col("b"))` used to raise `PlanError` on any Parquet source. The
    rewrite materializes the key in the map prefix, partitions on it, and projects it away.

    Oracle: the ordered sequence of KEY values must match single-node exactly, and the rows
    must be the same multiset. Row order *within* a tie is unspecified for any sort, so an
    ordered row comparison would not be a valid oracle.
    """
    import pyarrow.parquet as pq

    rng = np.random.default_rng(3)
    n = 30_000
    t = pa.table(
        {
            "a": rng.integers(0, 50, n).astype("int64"),
            "b": rng.integers(0, 50, n).astype("int64"),
            "s": [f"n{i % 37}" for i in range(n)],
        }
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=3_000)

    def rowset(tb):
        return sorted(map(str, tb.to_pylist()))

    cases = [
        (
            lambda d: d.sort(col("a") + col("b")),
            lambda tb: [
                x + y
                for x, y in zip(tb.column("a").to_pylist(), tb.column("b").to_pylist(), strict=True)
            ],
        ),
        (
            lambda d: d.sort(col("a") + col("b"), descending=True),
            lambda tb: [
                x + y
                for x, y in zip(tb.column("a").to_pylist(), tb.column("b").to_pylist(), strict=True)
            ],
        ),
        (
            lambda d: d.sort(col("a") * 2).filter(col("b") > 10),
            lambda tb: [x * 2 for x in tb.column("a").to_pylist()],
        ),
        (
            lambda d: d.sort(col("s").str.upper()),
            lambda tb: [x.upper() for x in tb.column("s").to_pylist()],
        ),
        (
            lambda d: d.sort(col("a") + col("b"), col("b")),
            lambda tb: [
                x + y
                for x, y in zip(tb.column("a").to_pylist(), tb.column("b").to_pylist(), strict=True)
            ],
        ),
    ]
    for build, keyseq in cases:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema  # the hidden sort key never leaks
        assert "__sort_key" not in dist.column_names
        assert keyseq(single) == keyseq(dist)  # globally ordered, same key sequence
        assert rowset(single) == rowset(dist)  # same rows


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_global_window_matches_single_node(cluster_tmp_path, transport):
    """`<agg>(x) OVER ()` — no PARTITION BY, no ORDER BY — distributes as a whole-relation
    aggregate broadcast: a zero-key mergeable aggregate, then a stateless map that appends
    the scalar. It used to raise `PlanError` (nothing to hash-shuffle on).

    A window that is neither hash-shuffleable nor offsettable (`lag` needs rows its bucket
    does not hold) must still fail loudly rather than silently run on one node behind a quiet
    perf cliff. The *ordered* global window is covered by
    `test_distributed_ordered_global_window_matches_single_node`.
    """
    import pyarrow.parquet as pq

    rng = np.random.default_rng(9)
    n = 30_000
    t = pa.table(
        {"k": rng.integers(0, 20, n).astype("int64"), "v": rng.integers(0, 100, n).astype("int64")}
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=3_000)

    def rowset(tb):
        return sorted(map(str, tb.to_pylist()))

    cases = [
        lambda d: d.with_columns(total=col("v").sum().over()),
        lambda d: d.with_columns(s=col("v").sum().over(), m=col("v").max().over()),
        lambda d: d.with_columns(a=col("v").mean().over()),
        lambda d: d.with_columns(t=col("v").sum().over()).with_columns(share=col("v") / col("t")),
        lambda d: d.with_columns(t=col("v").sum().over("k")),  # partitioned: regression guard
    ]
    for build in cases:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema
        assert rowset(single) == rowset(dist)

    # A global window outside the offsettable set still has no distributed path; it must
    # raise, not quietly fall back to one node.
    #
    # The control is `lead`, not `lag`. A global `lag` used to be the example here and now
    # routes — its source rows are the bounded set immediately behind it, which the ordered
    # buckets carry across their cut (`dist/global_window/boundary.py`). `lead` reads the
    # bucket the offset walk has not reached, so no rolling tail carries it. This is the same
    # move `ed4b39ce` made in `tests/unit/test_dist_routing_without_ray.py`, which is the
    # other place a table of "what cannot be distributed" outlived the gap it described.
    with pytest.raises(PlanError):
        bt.read.parquet(path).with_columns(p=bt.lead(col("v"), 1).over(order_by="v")).collect(
            distributed=True, num_workers=4, transport=transport
        )


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_ordered_global_window_matches_single_node(
    cluster_tmp_path, transport, monkeypatch
):
    """`row_number() OVER (ORDER BY v)` and the running aggregates distribute by *order*.

    A global window has one partition over every row, so there is nothing to hash-shuffle on
    — which is why this shape used to raise `PlanError` outright. It splits along the order
    instead: range-partition into ordered buckets, window each on its own worker, then shift
    each bucket by the prior buckets' contribution (`dist/global_window/`). The result must be
    the single-node result, row for row.

    The cases below exercise every offset in the algebra: `row_number`, `rank`, the gap-free
    `dense_rank` (whose shift is *distinct keys*, not rows), the running `sum`/`count`, the
    element-wise running `min`/`max`, `avg` (offset through an injected running sum and count,
    whose private helper columns must not leak), `first_value`, several functions at once, a
    descending key (buckets visited in reverse), and a key with heavy ties, where a peer group
    split across a bucket boundary would move every rank and every running total after it.

    `row_number` is asserted only over the *unique* key `u`. Over a tied key its value is
    genuinely unspecified: which of two peers is "first" depends on the order the rows reach
    the kernel, which partitioning changes. That is not a property of this executor — the
    pre-existing partitioned distributed window disagrees with single-node on exactly the same
    query — so pinning it here would assert something the engine does not promise. `rank`,
    `dense_rank` and the running aggregates are peer-invariant and *are* asserted over ties.
    """
    import pyarrow.parquet as pq

    from batcher import dense_rank, first_value, rank, row_number

    rng = np.random.default_rng(17)
    n = 40_000
    t = pa.table(
        {
            "k": rng.integers(0, 20, n).astype("int64"),
            # `u` is unique, `v` near-unique, and `tied` has ~40 rows per distinct value, so
            # peer groups are wide enough that a bucket boundary would have to split one.
            "u": np.arange(n).astype("int64"),
            "v": rng.integers(0, 1_000_000, n).astype("int64"),
            "tied": rng.integers(0, 1_000, n).astype("int64"),
            "w": rng.integers(0, 100, n).astype("float64"),
        }
    )
    path = str(cluster_tmp_path / "gw.parquet")
    pq.write_table(t, path, row_group_size=2_500)

    def rowset(tb):
        return sorted(map(str, tb.to_pylist()))

    cases = [
        lambda d: d.with_columns(r=row_number().over(order_by="u")),
        lambda d: d.with_columns(r=rank().over(order_by="v")),
        lambda d: d.with_columns(r=dense_rank().over(order_by="tied")),
        lambda d: d.with_columns(s=col("w").sum().over(order_by="v")),
        lambda d: d.with_columns(c=col("w").count().over(order_by="v")),
        lambda d: d.with_columns(lo=col("w").min().over(order_by="v")),
        lambda d: d.with_columns(hi=col("w").max().over(order_by="v")),
        lambda d: d.with_columns(a=col("w").mean().over(order_by="v")),
        lambda d: d.with_columns(f=first_value(col("w")).over(order_by="v")),
        lambda d: d.with_columns(
            r=row_number().over(order_by="u"),
            s=col("w").sum().over(order_by="u"),
            a=col("w").mean().over(order_by="u"),
        ),
        # Descending: the driver walks the buckets in reverse so the offsets still accumulate
        # in global order.
        lambda d: d.with_columns(r=row_number().over(order_by=[("u", True)])),
        lambda d: d.with_columns(s=col("w").sum().over(order_by=[("tied", True)])),
        # Ties on the ORDER BY: `rank` shares the min rank across a peer group, and the
        # running aggregates take the end-of-peer-group value, so a peer group split across
        # two buckets would show up in these two and nowhere else.
        lambda d: d.with_columns(r=rank().over(order_by="tied")),
        lambda d: d.with_columns(s=col("w").sum().over(order_by="tied")),
    ]
    for build in cases:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema, "the injected avg helper columns leaked"
        assert rowset(single) == rowset(dist)

    # A `QUALIFY`-shaped filter is fused by Kyber into the window's `rank_limit`, which the
    # offsets refuse: `rank_limit` drops rows by rank, and a bucket only knows the rank
    # *within itself*, so filtering per bucket would keep the wrong rows. This used to raise
    # `PlanError`. It now distributes without filtering per bucket
    # (`dist.executor._global_row_number_topn`): a `row_number` bound is the mergeable top-N
    # `ORDER BY u LIMIT k`, re-numbered over the k survivors, and a `rank` bound is unfused
    # so the ordered buckets compute the *global* rank and the filter re-applies over it. So
    # the expectation is the stronger one: it runs on the fleet and equals single-node.
    # `row_number` is bounded over the unique `u`, so which rows survive is defined; `rank`
    # keeps every row tied at the cut on both paths, so it is asserted over the tied key.
    fused = [
        lambda d: d.with_columns(r=row_number().over(order_by="u")).filter(col("r") <= 100),
        lambda d: d.with_columns(r=row_number().over(order_by=[("u", True)])).filter(
            col("r") <= 100
        ),
        lambda d: d.with_columns(r=rank().over(order_by="tied")).filter(col("r") <= 100),
    ]
    # Agreeing with single-node is not enough on its own: a silent run on one node agrees
    # too. So each shape must also reach a distributed driver, recorded by a pass-through spy
    # on the defining modules and the packages that re-export them.
    import importlib

    fired: list[str] = []
    for attr, modules in (
        ("_distributed_topn", ("batcher.dist.executors.sort",)),
        ("execute_topn_flight", ("batcher.dist.flight_sort",)),
        ("execute_global_window_disk", ("batcher.dist.global_window.disk",)),
        ("execute_global_window_flight", ("batcher.dist.global_window.flight",)),
    ):
        original = getattr(importlib.import_module(modules[0]), attr)

        def spy(*args, _name=attr, _original=original, **kwargs):
            fired.append(_name)
            return _original(*args, **kwargs)

        for module in (*modules, "batcher.dist.global_window"):
            if hasattr(importlib.import_module(module), attr):
                monkeypatch.setattr(importlib.import_module(module), attr, spy)
    for build in fused:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        fired.clear()
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert fired, "the fused global ranking did not reach a distributed driver"
        assert single.num_rows >= 100, "the bound must keep rows for the comparison to mean much"
        assert single.schema == dist.schema
        assert rowset(single) == rowset(dist)


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_provably_empty_relation_runs_everywhere(cluster_tmp_path, transport):
    """Kyber folds a provably-false predicate to `Limit(0)`. Every operator above it must
    still execute — there is no data to distribute, so one node is the *optimal* plan, not a
    perf cliff. `window` used to raise, because the folded `Limit` reads as a pipeline
    breaker and `Window` is not a `_split_at` pass-through.
    """
    import pyarrow.parquet as pq

    n = 20_000
    t = pa.table(
        {"k": (np.arange(n) % 20).astype("int64"), "v": (np.arange(n) % 97).astype("int64")}
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=2_000)

    never = col("v") > 10**9
    shapes = [
        lambda d: d.filter(never).sort("v"),
        lambda d: d.filter(never).select("k").distinct(),
        lambda d: d.filter(never).with_columns(t=col("v").sum().over("k")),
        lambda d: d.filter(never).with_columns(t=col("v").sum().over()),
        lambda d: d.filter(never).group_by("k").agg(s=col("v").sum()),
        lambda d: d.filter(never).limit(5),
    ]
    for build in shapes:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert dist.num_rows == 0 and single.num_rows == 0
        assert single.schema == dist.schema


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_breaker_beneath_breaker_is_not_run_per_partition(cluster_tmp_path, transport):
    """A pipeline breaker beneath another breaker must not be run as a per-partition map prefix.

    The aggregate and join executors ship the inner plan to every worker and re-run it against
    that worker's partition. That is sound only for a map-only prefix. With a breaker inside:

    * `limit(100).group_by(k).agg(count())` kept 100 rows **per partition**, so on 4 workers
      every count came back 4x too large;
    * `group_by(k).agg(sum).group_by().agg(max)` handed the outer aggregate per-partition
      partial groups, so `max` read a partial sum;
    * `limit(5).join(dim)` returned `workers x 5` rows.

    All three returned WRONG VALUES silently — no error. They are now `requires_staging`, so
    the inner breaker runs as its own distributed stage first.
    """
    import pyarrow.parquet as pq

    n = 20_000
    t = pa.table(
        {"k": (np.arange(n) % 20).astype("int64"), "v": (np.arange(n) % 97).astype("int64")}
    )
    dim = pa.table({"k": np.arange(20, dtype="int64"), "lbl": [f"g{i}" for i in range(20)]})
    pm, pd_ = str(cluster_tmp_path / "m.parquet"), str(cluster_tmp_path / "d.parquet")
    pq.write_table(t, pm, row_group_size=2_000)
    pq.write_table(dim, pd_, row_group_size=5)

    def rowset(tb):
        return sorted(map(str, tb.to_pylist()))

    cases = [
        lambda: bt.read.parquet(pm).limit(100).group_by("k").agg(n=count()),
        lambda: bt.read.parquet(pm).limit(100).group_by().agg(s=col("v").sum()),
        lambda: (
            bt.read.parquet(pm).group_by("k").agg(s=col("v").sum()).group_by().agg(m=col("s").max())
        ),
        lambda: bt.read.parquet(pm).limit(5).join(bt.read.parquet(pd_), on="k"),
        lambda: bt.read.parquet(pm).limit(100).with_columns(s=col("v").sum().over("k")),
        lambda: (
            bt.read.parquet(pm)
            .limit(200)
            .group_by("k")
            .agg(s=col("v").sum())
            .group_by()
            .agg(m=col("s").max())
        ),
    ]
    for build in cases:
        single = build().collect(distributed=False)
        dist = build().collect(distributed=True, num_workers=4, transport=transport)
        assert single.num_rows == dist.num_rows
        assert rowset(single) == rowset(dist)  # VALUES, not just row counts


def test_an_unsound_one_shot_shape_never_returns_wrong_values(cluster_tmp_path):
    """With staging explicitly disabled, a breaker-under-breaker must not compute *wrongly*.

    Silently evaluating the inner plan once per partition is the wrong-answer bug the cases
    above enumerate, and it is the thing that must never happen. Refusing used to be the only
    safe answer available, so this test asserted the `PlanError`.

    It is no longer the only one. `orchestration.stages._stage_if_optimization_requires_it`
    asks the staging question of the plan **Kyber produced**, so a shape the one-shot
    dispatcher cannot route is staged even when the caller passed `adaptive=False` — which is
    what the refusal's own message always told the caller to do. Asserting the raise now
    pins the weaker of the two guarantees, and would fail the moment the engine got better at
    the query rather than worse at it.

    So the claim is the invariant instead: the answer equals the single-node answer. A
    per-partition evaluation would return a different one, which is exactly what a raise was
    standing in for. The refusal is still checked, on a shape that genuinely has no
    decomposition — see the `lead` control in
    `test_distributed_global_window_matches_single_node` — so "refusals are still visible"
    keeps its own coverage rather than riding on this test.
    """
    import pyarrow.parquet as pq

    n = 5_000
    t = pa.table(
        {"k": (np.arange(n) % 20).astype("int64"), "v": (np.arange(n) % 97).astype("int64")}
    )
    path = str(cluster_tmp_path / "m.parquet")
    pq.write_table(t, path, row_group_size=1_000)

    def build():
        return bt.read.parquet(path).limit(100).group_by("k").agg(n=count())

    single = build().collect(distributed=False)
    dist = build().collect(distributed=True, num_workers=4, transport="disk", adaptive=False)
    assert single.schema == dist.schema
    assert _norm(single) == _norm(dist)
    # The shape really is the unsound one: 100 rows kept globally, not 100 per partition.
    assert sum(r["n"] for r in dist.to_pylist()) == 100


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_row_wise_reshapers_and_row_index(cluster_tmp_path, transport):
    """`unpivot`, `with_row_index`, `with_random` and `tail` distribute exactly.

    `unpivot` (melt) is stateless and row-wise — the neutral `plan.logical.is_streamable`
    already said so, but the distributed dispatcher kept its own list and had drifted.

    `with_row_index` is a single global counter, so a per-partition run would restart it at
    zero on every worker. It runs its row-wise input distributed and numbers the rows on the
    driver, where `_distributed_map` has already assembled the partitions in source order.
    `with_random` (position-keyed hash) lowers to `RowId` too. `tail` is an offset `Limit`, which
    takes the order-preserving limit path — hence the ordered comparison here.
    """
    import pyarrow.parquet as pq

    n = 20_000
    t = pa.table(
        {
            "k": (np.arange(n) % 20).astype("int64"),
            "v": (np.arange(n) % 97).astype("int64"),
            "w": (np.arange(n) % 13).astype("int64"),
        }
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=2_000)

    unordered = [lambda d: d.select("k", "v", "w").unpivot(index="k")]
    ordered = [
        lambda d: d.with_row_index("i"),
        lambda d: d.with_row_index("i", offset=100),
        lambda d: d.with_random("r", seed=7),
        lambda d: d.tail(10),
        lambda d: d.with_row_index("i").filter(col("i") < 5),
    ]
    for build in unordered:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema
        assert sorted(map(str, single.to_pylist())) == sorted(map(str, dist.to_pylist()))
    for build in ordered:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema  # incl. the index's non-nullable field
        assert single.to_pydict() == dist.to_pydict()  # row-for-row, in order


@pytest.mark.parametrize("transport", ["disk", "flight"])
def test_distributed_sample_matches_single_node(cluster_tmp_path, transport):
    """`sample(fraction)` is a per-row predicate — a seeded hash of the row's values — so it
    distributes exactly. A *fixed-count* `sample(n=)` keeps the `n` smallest-hash rows of the
    whole relation, so it is a breaker and must NOT run per partition (each worker would keep
    its own `n`); it stays refused.

    This only holds because projection pushdown no longer prunes columns beneath a `Sample`:
    the hash reads every column, so a worker that read a pruned scan sampled a different row
    set than single-node did.
    """
    import pyarrow.parquet as pq

    n = 20_000
    t = pa.table(
        {
            "k": (np.arange(n) % 20).astype("int64"),
            "v": (np.arange(n) % 97).astype("int64"),
            "w": (np.arange(n) % 13).astype("int64"),
        }
    )
    path = str(cluster_tmp_path / "t.parquet")
    pq.write_table(t, path, row_group_size=2_000)

    def rowset(tb):
        return sorted(map(str, tb.to_pylist()))

    cases = [
        lambda d: d.sample(0.1, seed=42),
        lambda d: d.sample(0.1, seed=42).select("k"),  # projection must not move the sample
        lambda d: d.sample(0.1, seed=42).group_by("k").agg(s=col("v").sum()),
        lambda d: d.filter(col("v") > 10).sample(0.2, seed=1),
    ]
    for build in cases:
        single = build(bt.read.parquet(path)).collect(distributed=False)
        dist = build(bt.read.parquet(path)).collect(
            distributed=True, num_workers=4, transport=transport
        )
        assert single.schema == dist.schema
        assert rowset(single) == rowset(dist)

    # Fixed-count sample is not row-wise, so it once reached `_unsupported` and was refused
    # on distributed data. It is mergeable top-N — a row among the globally `n` smallest
    # hashes is among its own partition's `n` smallest, so re-applying the operator to the
    # union of the per-partition results selects exactly the global answer — and
    # `dist/executor.py` now runs it that way. This asserts the answer rather than the
    # refusal, and at two widths, because "keeps `n` per worker" is the failure it replaced:
    # that bug shows up as a row *count* that scales with `num_workers`.
    single_n = bt.read.parquet(path).sample(n=5, seed=3).collect(distributed=False)
    assert single_n.num_rows == 5
    for workers in (4, 8):
        dist_n = (
            bt.read.parquet(path)
            .sample(n=5, seed=3)
            .collect(distributed=True, num_workers=workers, transport=transport)
        )
        assert dist_n.num_rows == 5, f"{workers} workers kept n rows each"
        assert rowset(single_n) == rowset(dist_n)


def test_an_aggregate_over_a_union_feeds_a_join_and_another_aggregate(cluster_tmp_path):
    """`union -> group_by` can feed another pipeline breaker, and gives single-node's answer.

    Both shapes were refused with a `PlanError`: the aggregate over the union was not a point
    the staging loop could cut at. The first group are the neighbours that always ran, one
    ingredient of the shape each. Each case is compared, because a partial group fed to the
    second breaker returns wrong counts rather than an error.
    """
    import pyarrow.parquet as pq

    n = 2_000
    t = pa.table(
        {"a": (np.arange(n) % 40).astype("int64"), "b": (np.arange(n) % 31).astype("int64")}
    )
    path = str(cluster_tmp_path / "au.parquet")
    pq.write_table(t, path, row_group_size=500)
    e = bt.read.parquet(path)
    unioned = e.select(k=col("a")).union(e.select(k=col("b")))
    counted = unioned.group_by("k").agg(m=count())
    scan_side = e.select(k=col("a"), z=col("b"))

    cases = {
        "aggregate over a union": counted,
        "aggregate over an aggregate": e.group_by("a").agg(m=count()).group_by("m").agg(c=count()),
        "distinct union into an aggregate": unioned.distinct().group_by("k").agg(c=count()),
        "distinct union into a left join": unioned.distinct().join(
            e.group_by("a").agg(m=count()).select(k=col("a")), on="k", how="left"
        ),
        "aggregate over a union, sorted": counted.filter(col("m") > 0).sort("k"),
        # The two that were refused.
        "aggregate over a union into a join": counted.join(scan_side, on="k"),
        "aggregate over a union into an aggregate": counted.group_by("m").agg(c=count()),
    }
    for name, ds in cases.items():
        single = ds.collect(distributed=False)
        dist = ds.collect(distributed=True, num_workers=4, transport="disk")
        assert dist.schema.names == single.schema.names, name
        assert sorted(map(str, dist.to_pylist())) == sorted(map(str, single.to_pylist())), name
        assert single.num_rows > 0, name


def test_positional_splits_are_identical_distributed():
    """A positional split places the same rows in the same parts on one node and on many.

    `split_at_indices` numbers rows with `RowId` and filters ranges over that number. `RowId`
    is defined to number the *assembled* result in its final global order, so the property
    under test is that the distributed path assembles in the same order the single-node one
    does — if it did not, every part would still hold the right *count* while holding the
    wrong rows, which is invariant #7 failing silently rather than loudly.

    Ordered comparison on purpose: the multiset of all parts together is unchanged even when
    the boundaries land in the wrong place, so an unordered check cannot see this at all.
    """
    ds = bt.from_arrow(_data()).sort("k", "v")
    parts = ds.split_at_indices([1, 16_384, 100_000])
    for i, part in enumerate(parts):
        single = part.collect()
        dist = part.collect(distributed=True, num_workers=4, transport="disk")
        assert dist.column("k").to_pylist() == single.column("k").to_pylist(), f"part {i} keys"
        assert dist.column("v").to_pylist() == single.column("v").to_pylist(), f"part {i} values"


def test_proportional_splits_are_identical_distributed():
    """The same for `split_proportionately`, whose cuts come from an eagerly executed count."""
    ds = bt.from_arrow(_data()).sort("k", "v")
    parts = ds.split_proportionately([0.1, 0.65])
    sizes = [p.count() for p in parts]
    assert sum(sizes) == 200_000 and all(s > 0 for s in sizes)
    for i, part in enumerate(parts):
        single = part.collect()
        dist = part.collect(distributed=True, num_workers=4, transport="disk")
        assert dist.column("k").to_pylist() == single.column("k").to_pylist(), f"part {i}"


@pytest.mark.parametrize("num_workers", [2, 4])
def test_split_parts_are_identical_distributed(num_workers):
    """`Dataset.split` returns the same parts on many workers as on one.

    `split` is built from a position column plus one range filter per part. Taking that
    position from a `row_number` window made the plan a *global* window (no PARTITION BY)
    that is then filtered, which the distributed executor refuses outright -- so the verb
    worked single-node and raised `PlanError` under `distributed=True`, alone among the
    frame verbs built the same way. It takes the position from a sort and `with_row_index`
    instead, which is the shape `split_at_indices` already used and distributes.

    The parts are compared in order and element-wise rather than with `assert_same`: the
    whole claim is *which* rows landed in *which* part, and a multiset comparison over the
    concatenation would hold for any reshuffling of the cut points.
    """
    table = pa.table({"i": list(range(50_000)), "v": [float(i % 97) for i in range(50_000)]})
    ds = bt.from_arrow(table)
    single = [p.collect(distributed=False).to_pydict() for p in ds.split(3, order_by="i")]
    many = [
        p.collect(distributed=True, num_workers=num_workers).to_pydict()
        for p in ds.split(3, order_by="i")
    ]
    assert [len(p["i"]) for p in single] == [16667, 16667, 16666]
    assert [len(p["i"]) for p in many] == [len(p["i"]) for p in single]
    for one, lots in zip(single, many, strict=True):
        assert one == lots


def test_split_equal_drops_the_remainder_distributed():
    """``equal=True`` gives every part the same size on the distributed path too."""
    ds = bt.from_arrow(pa.table({"i": list(range(10_000))}))
    parts = [
        p.collect(distributed=True, num_workers=2).to_pydict()["i"]
        for p in ds.split(3, order_by="i", equal=True)
    ]
    assert [len(p) for p in parts] == [3333, 3333, 3333]
    assert sorted(x for p in parts for x in p) == list(range(9999))
