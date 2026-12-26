"""What an aligned run does when a unit fails, its worker dies, or its query is cancelled.

On a warm fleet the units are actor calls made under a lease on that fleet. Ray raises a
unit's own error as a `RayError`, the same family as a dead actor, so every failure was taken
for a dead actor: the units ran again as plain tasks while the lease was still held, and the
lease is what stops the fleet from giving back the cores those tasks need.
"""

from __future__ import annotations

import importlib
import sys

import pytest

from _fake_ray import install_fake_ray
from batcher._internal.errors import QueryCancelledError
from batcher.dist.executors.aligned import run, transfer

pytestmark = pytest.mark.unit

_CALLS = [("ir", [], None, "{}")] * 4


def _raises(exc: BaseException):
    def ref():
        raise exc

    return ref


@pytest.fixture
def fake_ray(monkeypatch):
    # Its actor class is declared at import with the real `ray.remote`, which the fake lacks.
    importlib.import_module("batcher.dist.flight_worker")
    install_fake_ray(monkeypatch)
    ray = sys.modules["ray"]

    class RayActorError(ray.exceptions.RayError):
        pass

    ray.exceptions.RayActorError = RayActorError
    ray.put = lambda value: value
    ray.cancelled = []
    ray.cancel = ray.cancelled.append
    monkeypatch.setattr("batcher.core.runtime.check_cancelled", lambda what: None)
    monkeypatch.setattr(transfer, "result_budget", lambda: 1 << 30)  # reads the engine
    return ray


def _on_a_warm_fleet(monkeypatch, unit_ref):
    """Run `_CALLS` with a one-worker warm fleet whose calls all return `unit_ref`."""
    log: list[str] = []
    method = type("M", (), {"remote": staticmethod(lambda *a: unit_ref)})
    actor = type("A", (), {"aligned_units": method})()
    answer = [([], "metrics", (0.0, 0.0, 0, 0.0, 0.0))]

    monkeypatch.setattr("batcher.dist.fleet.borrow_warm_session_fleet", lambda: [actor])
    monkeypatch.setattr("batcher.dist.fleet.release_session_lease", lambda: log.append("release"))
    monkeypatch.setattr("batcher.dist.fleet.yield_session_fleet", lambda cpus: log.append("yield"))

    class _Task:
        @staticmethod
        def options(**kw):
            log.append("task")
            remote = staticmethod(lambda units, held, empties: lambda: answer * len(units))
            return type("O", (), {"remote": remote})

    monkeypatch.setattr(run, "_aligned_units_task", _Task)
    return log, lambda: run._run_units(_CALLS, {}, {}, unit_cpus=1, slots=2)


def test_a_units_own_failure_is_raised_not_rerun(fake_ray, monkeypatch):
    log, go = _on_a_warm_fleet(monkeypatch, _raises(fake_ray.exceptions.RayTaskError("bad cast")))
    with pytest.raises(fake_ray.exceptions.RayTaskError):
        go()
    assert log == ["release"]


def test_a_lost_actor_gives_its_lease_back_before_the_tasks_run(fake_ray, monkeypatch):
    log, go = _on_a_warm_fleet(monkeypatch, _raises(fake_ray.exceptions.RayActorError("gone")))
    assert len(go()) == len(_CALLS)
    assert log[:2] == ["release", "yield"], "the fleet was asked for its cores while leased"
    assert log.count("release") == 1, "a lease that was already returned was returned again"


def test_a_failed_unit_cancels_the_rest(fake_ray):
    refs = [_raises(fake_ray.exceptions.RayTaskError("bad cast")), lambda: 1, lambda: 2]
    with pytest.raises(fake_ray.exceptions.RayTaskError):
        transfer.gather_units([1, 2, 3], 3, lambda task, units: refs[task])
    assert fake_ray.cancelled == refs[1:]


def test_a_cancelled_query_stops_its_units(fake_ray, monkeypatch):
    def cancelled(what):
        raise QueryCancelledError("cancelled")

    monkeypatch.setattr("batcher.core.runtime.check_cancelled", cancelled)
    refs = [lambda: 1, lambda: 2]
    with pytest.raises(QueryCancelledError):
        transfer.gather_units([1, 2], 2, lambda task, units: refs[task])
    assert fake_ray.cancelled == refs


def test_a_hoisted_broadcast_runs_under_the_querys_config(monkeypatch):
    """The subtrees are evaluated on pool threads, which do not inherit context variables."""
    import dataclasses

    import pyarrow as pa

    from batcher.config import active_config, config_context
    from batcher.dist.executors.aligned import hoist
    from batcher.dist.executors.aligned.analysis import AlignedCut, KeyClass
    from batcher.plan.logical import Join, JoinOutputCol, Scan
    from batcher.plan.schema import SchemaRef

    schema = SchemaRef.from_arrow(pa.schema([("k", pa.int64())]))
    out = (JoinOutputCol("left", "k", "k"),)
    body = Join(Scan(0, schema), Scan(1, schema), ("k",), ("k",), "semi", out)
    cut = AlignedCut(body, None, KeyClass.by_file(0), frozenset({0}), frozenset({1}))
    seen: list[int] = []

    def evaluate(node, scanned, sources, workers):
        seen.append(active_config().distributed.recovery_max_attempts)
        return pa.table({"k": pa.array([1], pa.int64())})

    monkeypatch.setattr(hoist, "evaluate_broadcast", evaluate)
    monkeypatch.setattr(hoist, "on_node_schema", lambda *a: None)
    cfg = active_config()
    pinned = dataclasses.replace(
        cfg, distributed=dataclasses.replace(cfg.distributed, recovery_max_attempts=17)
    )
    with config_context(pinned):
        hoist.hoist_broadcasts(body, cut, [None, None], {}, 2, {})
    assert seen == [17]
