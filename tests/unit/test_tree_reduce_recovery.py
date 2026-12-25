"""A combiner tree recovers a bucket its worker is alive for but cannot serve.

The tree learns what it lost by pinging the fleet, which finds dead workers and nothing else.
A worker that answers and has lost one bucket -- a spill file gone with its disk -- looks
healthy, so the retry regenerated nothing and asked for the same bucket until the attempts ran
out. The failing combiner now names the tickets it could not read.
"""

from __future__ import annotations

import sys

import pytest

from _fake_ray import install_fake_ray
from batcher._internal.errors import RetryableShuffleError

pytestmark = pytest.mark.unit

STAGE = 40


class _Method:
    def __init__(self, fn):
        self.remote = fn


class _Worker:
    """An actor that answers its liveness ping and records the maps it is asked to re-run."""

    def __init__(self, wid: int, remapped: list) -> None:
        self.addr = _Method(lambda: lambda: f"addr-{wid}")

        def map_publish(*args):
            src = args[6]
            remapped.append((wid, src))
            return lambda: f"new-{wid}"

        self.map_publish = _Method(map_publish)


@pytest.fixture
def tree(monkeypatch):
    """`_tree_reduce_with_recovery` over three live workers and a scripted `_tree_reduce`."""
    pytest.importorskip("ray", reason="ray not installed")
    from batcher.dist import flight_aggregate  # before the fake, which declares no actors

    install_fake_ray(monkeypatch)
    ray = sys.modules["ray"]
    ray.exceptions.RayActorError = type("RayActorError", (ray.exceptions.RayError,), {})

    from batcher.dist.executors import ray_runtime

    monkeypatch.setattr(ray_runtime, "draining_workers", lambda actors, workers: set())
    monkeypatch.setattr("batcher.core.runtime.check_cancelled", lambda what: None)
    remapped: list[tuple[int, int]] = []
    addrs = [f"addr-{i}" for i in range(3)]

    def lose(tickets: tuple[str, ...]):
        """Fail the first attempt with a combiner that could not read `tickets`."""
        attempts: list[list[str]] = []

        def reduce(actors, leaf_addrs, *args):
            attempts.append(list(leaf_addrs))
            if len(attempts) > 1:
                return ["answer"]
            cause = RetryableShuffleError("combiner lost sources")
            cause.tickets = tickets
            exc = ray.exceptions.RayTaskError("combine failed")
            exc.cause = cause
            raise exc

        monkeypatch.setattr(flight_aggregate, "_tree_reduce", reduce)
        out = flight_aggregate._tree_reduce_with_recovery(
            [_Worker(i, remapped) for i in range(3)],
            addrs,
            ["p0", "p1", "p2"],
            "map",
            "gk",
            "aj",
            1,
            2,
            8,
            3,
            stage_base=STAGE,
        )
        return out, attempts, remapped

    return lose


def test_a_leaf_lost_on_a_live_worker_is_regenerated_elsewhere(tree):
    out, attempts, remapped = tree((f"7/{STAGE}/1/0/0",))
    assert out == ["answer"]
    assert [src for _wid, src in remapped] == [1], "only the bucket's own source"
    assert remapped[0][0] != 1, "sent back to the worker that could not serve it"
    assert attempts[1] == ["addr-0", f"new-{remapped[0][0]}", "addr-2"]


def test_a_lost_interior_partial_regenerates_no_source(tree):
    """The next attempt rebuilds every level above the leaves, so there is nothing to re-map."""
    out, attempts, remapped = tree((f"7/{STAGE + 1}/1/0/0",))
    assert out == ["answer"]
    assert remapped == []
    assert len(attempts) == 2
