"""An actor pool stops for a function's own error or a cancel, and runs under the query's settings.

A function's exception arrives as a `RayError`, the same family as a dead actor. The warm pools
took one for the other: they threw away the loaded model and ran the whole stage a second time
before reporting the same error. The pools also never asked whether their query was cancelled,
and their workers ran under their own default settings rather than the driver's.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

ray = pytest.importorskip("ray", reason="actor pools need the optional ray extra")

from ray.exceptions import RayActorError, RayTaskError  # noqa: E402

from batcher._internal.errors import QueryCancelledError  # noqa: E402
from batcher.config import active_config, config_context  # noqa: E402
from batcher.core.runtime import cancel_query, query_scope  # noqa: E402
from batcher.dist.executors import map as dist_map  # noqa: E402

pytestmark = pytest.mark.unit


def _function_error() -> RayTaskError:
    return RayTaskError("run", "Traceback", ZeroDivisionError("division by zero"))


@pytest.fixture
def rerun(monkeypatch) -> list[str]:
    """Record a second run of the stage rather than starting one."""
    seen: list[str] = []

    def drive(*_a, **_k):
        seen.append("rerun")
        return ["again"], None, None

    monkeypatch.setattr(dist_map, "_drive_actor_pool", drive)
    monkeypatch.setattr(
        dist_map, "_evict_pipeline_pools", lambda *_a: seen.append("model discarded")
    )
    return seen


def _run(route: str, error: Exception, monkeypatch):
    def fails(*_a, **_k):
        raise error

    monkeypatch.setattr(dist_map, "_run_resident_pool", fails)
    if route == "scoped":
        return dist_map._run_scoped_pool(None, ["p"], {}, 1, 2, {})
    if route == "warm":
        return dist_map._run_warm_pool(None, ["p"], {}, 1, 2)

    def gather(launch):
        return fails() if launch == "actors" else dist_map._drive_actor_pool()

    return dist_map._gather_with_pool_recovery(gather, "actors", "tasks", None, ["a"])


@pytest.mark.parametrize("route", ["scoped", "warm", "aggregate"])
def test_a_functions_own_error_does_not_rerun_the_stage(route, rerun, monkeypatch):
    with pytest.raises(RayTaskError, match="Traceback"):
        _run(route, _function_error(), monkeypatch)
    assert rerun == []


@pytest.mark.parametrize("route", ["scoped", "warm", "aggregate"])
def test_a_lost_actor_still_reruns_the_stage(route, rerun, monkeypatch):
    _run(route, RayActorError(), monkeypatch)
    assert rerun == ["model discarded", "rerun"]


class _Method:
    def __init__(self, name: str) -> None:
        self.calls: list[tuple] = []
        self.name = name

    def remote(self, *args):
        self.calls.append(args)
        return f"{self.name}-{len(self.calls)}"


class _Actor:
    def __init__(self) -> None:
        self.run = _Method("run")


def test_a_cancelled_stage_leaves_no_work_queued_on_a_warm_actor(monkeypatch):
    cancelled: list = []
    waits: list = []

    def wait(refs, num_returns=1, timeout=None):
        waits.append(timeout)
        assert len(waits) < 5, "the pool kept waiting after the cancel"
        cancel_query(query_id)
        return [], list(refs)

    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(ray, "cancel", cancelled.append)
    actor = _Actor()
    with query_scope() as query_id, pytest.raises(QueryCancelledError):
        dist_map._pipeline_actor_pool([actor], ["p0", "p1", "p2"], 2)
    assert len(actor.run.calls) == 2
    assert sorted(cancelled) == ["run-1", "run-2"]


def test_a_pool_ships_the_drivers_engine_settings(monkeypatch):
    actor = _Actor()

    def drive(_plan0, partitions, _opts, _lo, _hi, _policy, launch=None):
        for idx, part in enumerate(partitions):
            launch(actor, part, idx)
        return [], None, None

    monkeypatch.setattr(dist_map, "_drive_actor_pool", drive)
    monkeypatch.setattr(dist_map, "_record_actor_pool_reuse", lambda *_a: None)
    monkeypatch.setattr(dist_map, "_cold_start_devices", lambda *_a: 0)
    monkeypatch.setattr(dist_map, "_record_gpu_feedback", lambda *_a: None)
    base = active_config()
    config = dataclasses.replace(
        base,
        execution=dataclasses.replace(base.execution, morsel_rows=1234),
        distributed=dataclasses.replace(base.distributed, warm_inference_pools=False),
    )
    with config_context(config):
        dist_map._run_pool_stage(
            None,
            None,
            ["p0"],
            {},
            2,
            None,
            num_gpus=0,
            accelerator_type=None,
            resources=None,
            concurrency=(1, 2),
        )
    (_partition, _idx, shipped), *_ = actor.run.calls
    assert json.loads(shipped)["morsel_rows"] == 1234
    assert json.loads(shipped)["parallelism"] >= 1
