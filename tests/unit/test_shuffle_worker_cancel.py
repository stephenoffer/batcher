"""A cancelled shuffle stops the native work already running inside its Flight workers.

The barriers stop waiting on a cancelled query and `ray.cancel` what has not started, but a
worker call already inside the engine was out of reach: the engine's cancel registry is per
process and the query is registered only in the driver's. So each worker registers the plan
it serves under a key of its own (`flight_worker._plan_cancel_key`), its engine calls poll it,
and the driver's barrier flips it on every worker (`cancel_plan_on_workers`) as it raises.
The map side's engine fold also turned any engine error into a fallback to the Python fold,
which would have read a cancelled partition a second time, the slow way.
"""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import QueryCancelledError
from batcher._internal.native import engine
from batcher.dist import flight_worker
from batcher.dist.executors.partition_io import (
    iter_partition_descriptor,
    native_partial_aggregate,
    partition_descriptors,
    streaming_map_buckets,
    streaming_partial_aggregate,
)
from batcher.dist.executors.ray_runtime import reduce as reduce_mod
from batcher.dist.fleet import eviction
from batcher.dist.fleet.plan_id import mint_query_plan_id, reset_query_plan_id
from batcher.dist.flight_aggregate import _relabel_single_source
from batcher.plan.ir_specs import agg_spec_json

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def partition(tmp_path_factory):
    """One row-group partition of a grouped sum, as a map task receives it."""
    root = tmp_path_factory.mktemp("worker_cancel")
    for i in range(2):
        n = 20_000
        table = pa.table(
            {"k": [(j + i) % 31 for j in range(n)], "v": [float(j % 7) for j in range(n)]}
        )
        pq.write_table(table, root / f"p{i}.parquet", row_group_size=5_000)
    ds = bt.read.parquet(str(root)).group_by("k").agg(s=bt.col("v").sum())
    gk, aj = agg_spec_json(ds._plan)
    map_plan, sid = _relabel_single_source(ds._plan.input)
    [part] = partition_descriptors(ds._sources[sid], 1)
    return json.dumps(map_plan.to_ir()), gk, aj, part


@pytest.fixture
def plan_id():
    """A fresh plan id, its worker registration closed afterwards as `clear_plan` does."""
    pid = flight_worker.new_plan_id()
    yield pid
    flight_worker._forget_plan(pid)


def _cancelled_key(pid: int) -> str:
    key = flight_worker._plan_cancel_key(pid)
    assert engine().cancel_query(key), "the plan's registration was not open"
    return key


def test_an_uncancelled_plan_folds_on_every_path(partition, plan_id):
    """The control: the same calls, under a live registration, return their rows."""
    map_ir, gk, aj, part = partition
    key = flight_worker._plan_cancel_key(plan_id)
    nat = engine()
    assert native_partial_aggregate(nat, map_ir, gk, aj, part, "", query_id=key) is not None
    rows = iter_partition_descriptor(part)
    assert streaming_partial_aggregate(nat, map_ir, gk, aj, rows, "", query_id=key)[0].num_rows
    buckets = streaming_map_buckets(
        nat, map_ir, ["k"], iter_partition_descriptor(part), 2, "", query_id=key
    )
    assert sum(b.num_rows for bucket in buckets for b in bucket) == 40_000


def test_a_cancelled_plan_stops_the_engine_fold_rather_than_falling_back(partition, plan_id):
    map_ir, gk, aj, part = partition
    key = _cancelled_key(plan_id)
    with pytest.raises(QueryCancelledError):
        native_partial_aggregate(engine(), map_ir, gk, aj, part, "", query_id=key)


def test_a_cancelled_plan_stops_the_python_driven_folds(partition, plan_id):
    map_ir, gk, aj, part = partition
    key = _cancelled_key(plan_id)
    nat = engine()
    with pytest.raises(QueryCancelledError):
        streaming_partial_aggregate(
            nat, map_ir, gk, aj, iter_partition_descriptor(part), "", query_id=key
        )
    with pytest.raises(QueryCancelledError):
        streaming_map_buckets(
            nat, map_ir, ["k"], iter_partition_descriptor(part), 2, "", query_id=key
        )


def test_a_cancel_that_arrives_before_the_call_still_stops_it(partition, plan_id):
    """`cancel_plan` opens the registration if no call has, so a queued call starts cancelled."""
    map_ir, gk, aj, part = partition
    assert engine().cancel_query(flight_worker._plan_cancel_key(plan_id))
    flight_worker._use_plan(plan_id)  # what the worker call does at entry
    with pytest.raises(QueryCancelledError):
        native_partial_aggregate(
            engine(), map_ir, gk, aj, part, "", query_id=flight_worker._call_cancel_key()
        )


@pytest.fixture
def worker():
    pytest.importorskip("ray", reason="the worker is a Ray actor class")
    cls = flight_worker._FlightWorker.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker._engine_config = ""
    return worker


_ONE_PASS = {
    "top-n": lambda w, ir, part, pid: w.local_topn(ir, part, ir, plan_id=pid),
    "sort sample": lambda w, ir, part, pid: w.sample_quantiles(ir, "k", [0.5], part, plan_id=pid),
    "skew sample": lambda w, ir, part, pid: w.heavy_hitters(ir, "k", part, 0.01, plan_id=pid),
}


@pytest.mark.parametrize("call", _ONE_PASS.values(), ids=_ONE_PASS)
def test_a_cancelled_plan_stops_a_pass_that_shuffles_nothing(call, worker, partition, plan_id):
    """These ran their whole partition to the end after the query was cancelled."""
    map_ir, _gk, _aj, part = partition
    assert call(worker, map_ir, part, plan_id)
    _cancelled_key(plan_id)
    with pytest.raises(QueryCancelledError):
        call(worker, map_ir, part, plan_id)


def test_clearing_the_plan_closes_its_registration(plan_id):
    key = flight_worker._plan_cancel_key(plan_id)
    flight_worker._forget_plan(plan_id)
    assert not engine().cancel_query(key), "the plan's registration outlived its query"


def test_a_call_without_a_plan_id_polls_nothing(plan_id):
    flight_worker._use_plan(plan_id)
    flight_worker._use_plan(None)
    assert flight_worker._call_cancel_key() is None, "a stale key carried over to another call"


class _Actor:
    def __init__(self, sent: list[int], fail: bool = False) -> None:
        def remote(pid: int) -> None:
            if fail:
                raise RuntimeError("actor is gone")
            sent.append(pid)

        self.cancel_plan = type("_Method", (), {"remote": staticmethod(remote)})()


def test_the_barrier_tells_the_fleet_to_cancel_the_querys_plan(monkeypatch):
    from batcher.core.runtime import cancel_query, query_scope

    sent: list[int] = []
    actors = [_Actor(sent, fail=True), _Actor(sent), _Actor(sent)]
    monkeypatch.setattr(eviction, "fleet_actors_for_eviction", lambda: actors)
    pid, token = mint_query_plan_id()
    try:
        with query_scope() as query_id:
            reduce_mod._check("aggregate")  # the control: a live query signals nothing
            assert sent == []
            cancel_query(query_id)
            with pytest.raises(QueryCancelledError):  # a dead actor does not replace it
                reduce_mod._check("aggregate")
    finally:
        reset_query_plan_id(token)
    assert sent == [pid, pid]


def test_outside_a_query_scope_no_shared_fleet_plan_is_cancelled(monkeypatch):
    """A fleet's own default plan id serves every unscoped query, so it is never cancelled."""
    from batcher.core.runtime import cancel_query, query_scope

    sent: list[int] = []
    monkeypatch.setattr(eviction, "fleet_actors_for_eviction", lambda: [_Actor(sent)])
    with query_scope() as query_id:
        cancel_query(query_id)
        with pytest.raises(QueryCancelledError):
            reduce_mod._check("aggregate")
    assert sent == []


def test_the_worker_class_still_pickles():
    """Ray ships the actor class by value, with every global its methods name.

    The first version read the cancel key's `ContextVar` inside the methods, and a
    `ContextVar` cannot be pickled: every Flight fleet failed to start.
    """
    cloudpickle = pytest.importorskip("ray.cloudpickle", reason="Ray ships the class")
    assert cloudpickle.dumps(flight_worker._FlightWorker.__ray_metadata__.modified_class)
