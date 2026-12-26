"""A driver's first distributed query attaches to Ray before it asks for nodes.

The autoscaler SDK raises when Ray is not up. The request came first and swallowed that, so the
first query asked for nothing and then waited for nodes nobody had requested.
"""

from __future__ import annotations

import pytest

import batcher as bt
from batcher.dist import executor
from batcher.dist.executors.ray_runtime import autoscale_request
from batcher.plan.resource import SchedulingEnvelope

pytestmark = pytest.mark.unit


class _Stop(Exception):
    """Ends the query once the part under test has run."""


def _run(monkeypatch, *, attach):
    """Run a distributed query up to the autoscale wait; return what happened, in order."""
    calls: list[str] = []

    def ensure(_workers):
        calls.append("attach")
        attach()

    def wait(*_a):
        calls.append("wait")
        raise _Stop

    monkeypatch.setattr(executor, "_ensure_ray", ensure)
    monkeypatch.setattr(executor, "cluster_topology", lambda: {"cpus": 16.0})
    monkeypatch.setattr(executor, "request_autoscale", lambda *a: calls.append("request"))
    monkeypatch.setattr(executor, "release_autoscale", lambda: calls.append("release"))
    monkeypatch.setattr(executor, "await_autoscale", wait)
    ds = bt.from_pydict({"k": [1, 2]}).group_by("k").agg(n=bt.count())
    with pytest.raises(_Stop):
        executor.execute_distributed(
            ds._plan, ds._sources, envelope=SchedulingEnvelope(num_cpus=1.0, n_tasks=4)
        )
    return calls


def test_the_query_attaches_before_it_asks(monkeypatch):
    assert _run(monkeypatch, attach=lambda: None) == ["attach", "request", "wait", "release"]


def test_a_failed_attach_leaves_no_request_and_no_grant_behind(monkeypatch):
    from batcher.dist.executors.ray_runtime import current_envelope

    def refuse():
        raise _Stop

    assert _run(monkeypatch, attach=refuse) == ["attach"]
    assert current_envelope() is None


def test_a_refused_request_is_noted_rather_than_lost(monkeypatch):
    noted = []
    monkeypatch.setattr(autoscale_request, "note_suppressed", lambda *a: noted.append(a[1]))
    monkeypatch.setitem(__import__("sys").modules, "ray.autoscaler.sdk", None)
    autoscale_request._apply_autoscale_floor(8)
    assert noted == ["ask the autoscaler for capacity"]
