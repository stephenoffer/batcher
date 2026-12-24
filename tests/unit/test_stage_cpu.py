"""A Flight worker reports all of a stage's CPU, not just its metered sub-plans'."""

from __future__ import annotations

import json
import time

import pytest

from batcher.dist import flight_worker
from batcher.dist.executors.ray_runtime import stage_cpu as module
from batcher.dist.executors.ray_runtime.stage_cpu import StageCpu
from batcher.plan.profile.collect import ProfileCollector

pytestmark = pytest.mark.unit


class _Clock:
    def __init__(self) -> None:
        self.cpu = self.wall = 1_000

    def tick(self, cpu: int, wall: int = 0) -> None:
        self.cpu += cpu
        self.wall += wall


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def usage(clock) -> StageCpu:
    return StageCpu(lambda: clock.cpu, lambda: clock.wall)


def _doc(cpu: int, wall: int) -> str:
    return json.dumps({"ops": [], "query": {"cpu_ns": cpu, "wall_ns": wall}})


def test_the_remainder_completes_the_process_figure(usage, clock):
    clock.tick(500)  # before the query arrived: not its cost
    usage.open(7)
    clock.tick(900, 300)
    usage.open(7)  # a later call of the same stage does not restart the count
    clock.tick(100, 100)
    documents = [_doc(150, 40), "not json", _doc(50, 60)]
    rest = json.loads(usage.unreported(7, documents))
    # The clock already leaves metered CPU out, so only the wall clock is taken off.
    assert rest == {"ops": [], "query": {"cpu_ns": 1000, "wall_ns": 300, "shared": False}}
    assert usage.unreported(7, []) == "", "a second drain must not report the stage again"


def test_each_stage_is_counted_from_its_own_first_call(usage, clock):
    usage.open(7)
    clock.tick(100, 10)
    assert json.loads(usage.unreported(7, []))["query"]["cpu_ns"] == 100
    clock.tick(1_000, 10)  # the fleet is idle between stages
    usage.open(7)
    clock.tick(30, 10)
    assert json.loads(usage.unreported(7, []))["query"]["cpu_ns"] == 30


def test_two_queries_split_only_what_they_overlapped(usage, clock):
    usage.open(1)
    clock.tick(100)
    usage.open(2)
    clock.tick(200)
    assert usage.close(2) == (100, 0, True)
    clock.tick(50)
    assert usage.close(1) == (250, 0, True)


def test_a_query_nobody_drains_is_forgotten(usage, clock):
    for plan in range(StageCpu._OPEN_KEPT + 1):
        usage.open(plan)
    assert len(usage._open) == StageCpu._OPEN_KEPT
    assert usage.close(0) == (0, 0, False)


def test_a_finished_query_cannot_take_a_share_of_later_ones(usage, clock):
    """A call left over from it can start after its plan was cleared."""
    usage.open(1)
    usage.end(1)
    usage.open(1)
    usage.open(2)
    clock.tick(100)
    assert usage.close(2) == (100, 0, False)


def test_the_real_clock_and_the_documents_add_up_to_the_process():
    """Two queries on a worker, one running metered work: nothing is counted twice.

    Taking the documents off a plan's even share reported 150 for every 100 used here.
    """
    import numpy as np
    import pyarrow as pa

    from batcher._internal.native import engine
    from batcher.config import active_config

    values = np.arange(4_000_000)
    batches = pa.table({"k": values % 1000, "v": values}).to_batches()
    key = {"alias": "k", "expr": {"e": "col", "name": "k"}}
    total = {"alias": "s", "func": "sum", "input": {"e": "col", "name": "v"}}
    plan = json.dumps(
        {
            "op": "aggregate",
            "input": {"op": "scan", "source_id": 0},
            "group_keys": [key],
            "aggregates": [total],
        }
    )
    config = active_config().engine_config_json()
    real = StageCpu()
    real.open(1)
    real.open(2)
    start = time.process_time_ns()
    documents = [engine().execute_plan_metered(plan, [batches], config)[1] for _ in range(20)]
    used = time.process_time_ns() - start
    drains = [real.unreported(1, []), real.unreported(2, documents)]
    reported = sum(json.loads(d)["query"]["cpu_ns"] for d in (*documents, *filter(None, drains)))
    assert reported == pytest.approx(used, rel=0.1)


def test_a_worker_call_opens_its_query_and_clearing_the_plan_closes_it(monkeypatch, usage, clock):
    monkeypatch.setattr(module, "_STAGE_CPU", usage)
    monkeypatch.setattr(flight_worker, "_plan_cancel_key", lambda plan: f"plan-{plan}")
    before = flight_worker.current_plan_id()
    try:
        flight_worker._use_plan(41)
        assert 41 in usage._open
        flight_worker._forget_plan(41)
        flight_worker._use_plan(41)
        assert not usage._open
    finally:
        flight_worker.set_current_plan_id(before)


def test_the_profile_adds_the_remainder_in(usage, clock):
    usage.open(7)
    clock.tick(4_000_000, 1_000_000)
    metered = _doc(1_000_000, 500_000)
    profile = ProfileCollector()
    profile.worker_metrics = [json.loads(d) for d in (metered, usage.unreported(7, [metered]))]
    total = profile.to_profile(total_ms=1.0, rows=0).usage
    assert (total.cpu_ms, total.wall_ms) == (5.0, 1.0)
    assert total.cores_busy == 5.0
