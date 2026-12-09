"""The persistent-fleet staged loop re-runs a query for a lost worker, never for a raised task.

`api.adaptive.staging.execute_adaptive` retries the whole query on a fresh fleet when a worker
holding a cross-stage intermediate dies. It caught `RayTaskError` as that loss, and a
`RayTaskError` is also what a task that *raised* produces: a deterministic UDF error, or an
LLM call that failed, re-ran the whole query -- every side effect included -- up to
`fleet_max_attempts` times (six under the `spot` profile) before surfacing unchanged.

The decision is now the distributed fault taxonomy's (`is_worker_loss`): a dead actor or
node, or a task error carrying lost data, is retried; anything a task raised itself is not.
"""

from __future__ import annotations

import dataclasses
import sys

import pytest

from _fake_ray import install_fake_ray
from batcher._internal.errors import RetryableShuffleError
from batcher.api.adaptive import staging
from batcher.config import active_config, config_context

pytestmark = pytest.mark.unit

_ATTEMPTS = 3


@pytest.fixture
def ray_errors(monkeypatch) -> tuple[type, type]:
    """A fake `ray` with the actor-death type the staged loop also catches."""
    ray_error, task_error = install_fake_ray(monkeypatch)
    actor_error = type("RayActorError", (ray_error,), {})
    monkeypatch.setattr(sys.modules["ray.exceptions"], "RayActorError", actor_error, raising=False)
    return actor_error, task_error


def _run(monkeypatch, failure: BaseException) -> int:
    """Run the staged loop with every attempt failing as `failure`; return the attempt count."""
    calls: list[int] = []

    def attempt(*_args, **_kwargs):
        calls.append(1)
        raise failure

    monkeypatch.setattr(staging, "_execute_adaptive", attempt)
    base = active_config()
    cfg = base.replace(
        distributed=dataclasses.replace(
            base.distributed, persistent_fleet=True, fleet_max_attempts=_ATTEMPTS
        )
    )
    with config_context(cfg), pytest.raises(type(failure)):
        staging.execute_adaptive(None, [], None, distributed=True)
    return len(calls)


def test_a_task_that_raised_runs_once(monkeypatch, ray_errors):
    _actor_error, task_error = ray_errors
    assert _run(monkeypatch, task_error("ZeroDivisionError in a UDF")) == 1


def test_a_lost_actor_is_retried_on_a_fresh_fleet(monkeypatch, ray_errors):
    """The control: the loss the retry exists for still gets every attempt."""
    actor_error, _task_error = ray_errors
    assert _run(monkeypatch, actor_error("the worker holding stage 1 died")) == _ATTEMPTS


def test_a_task_error_carrying_lost_data_is_retried(monkeypatch, ray_errors):
    """A peer lost mid-fetch reaches the driver as a task error wrapping the transport's own
    `RetryableShuffleError`; that is a loss, not a bug."""
    _actor_error, task_error = ray_errors
    failure = task_error("fetch failed")
    failure.cause = RetryableShuffleError("peer unreachable")
    assert _run(monkeypatch, failure) == _ATTEMPTS
