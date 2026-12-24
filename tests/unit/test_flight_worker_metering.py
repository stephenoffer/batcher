"""The Flight transport's measurements reach the driver.

`Core measures, Kyber decides` is a contract, not a single-node convenience. The Flight
worker was the hole in it: it called the engine's *unmetered* entry point at every site, so
a distributed sort, join or window on the transport a real cluster actually uses taught the
cost model and the memory model nothing — while being the path that runs the largest inputs
and the one that spills.

A Flight worker is a long-lived actor whose methods return addresses, tickets and paths, so
unlike a disk-shuffle task it cannot hand its measurements back as a return value. The
driver drains them instead, which is what these cover. Everything here runs against a fake
`ray`, because the property under test is the plumbing, not the cluster.

The import of the module under test is at file scope on purpose: `batcher.dist` pulls in the
Flight worker, whose actor class is built by `@ray.remote` at *import* time. Importing it
after the stub is installed resolves that against the stub and raises a bare
`AttributeError` from a module that has nothing to do with what is being tested.
"""

from __future__ import annotations

import json

import pytest

from _fake_ray import install_fake_ray
from batcher.dist import flight_worker
from batcher.dist.executors.ray_runtime.metering import MetricsBuffer, drain_worker_metrics
from batcher.dist.fleet import plan_id

pytestmark = pytest.mark.unit


class _Handle:
    """A stand-in for one actor handle's `drain_metrics` remote method."""

    def __init__(self, documents: list[str] | None = None, dead: bool = False) -> None:
        self._documents = documents or []
        self._dead = dead
        self.drain_metrics = self

    def remote(self, *_query):
        if self._dead:
            raise RuntimeError("actor died after its work landed")
        return lambda: self._documents


class _Legacy:
    """A worker from an engine build that predates the drain — no such method."""


def _doc(kind: str, rows: int = 10) -> str:
    return json.dumps(
        {"ops": [{"op_id": 0, "kind": kind, "rows_in": rows, "rows_out": rows}], "query": {}}
    )


def test_every_worker_contributes_its_documents(monkeypatch):
    install_fake_ray(monkeypatch)

    out: list[dict] = []
    drain_worker_metrics([_Handle([_doc("sort")]), _Handle([_doc("sort")])], None, out)
    # A W-worker stage legitimately contributes W samples; they are not merged here.
    assert len(out) == 2
    assert [d["ops"][0]["kind"] for d in out] == ["sort", "sort"]


def test_a_dead_worker_costs_only_its_own_contribution(monkeypatch):
    install_fake_ray(monkeypatch)

    out: list[dict] = []
    drain_worker_metrics([_Handle([_doc("hash_join")]), _Handle(dead=True)], None, out)
    # The stage's rows are already computed by the time this runs. No statistic is worth
    # failing a finished query for.
    assert len(out) == 1


def test_a_worker_without_the_drain_is_skipped(monkeypatch):
    install_fake_ray(monkeypatch)

    out: list[dict] = []
    drain_worker_metrics([_Legacy(), _Handle([_doc("window")])], None, out)
    assert [d["ops"][0]["kind"] for d in out] == ["window"]


def test_draining_is_a_no_op_when_nothing_consumes_it(monkeypatch):
    install_fake_ray(monkeypatch)

    handle = _Handle([_doc("sort")])
    # With no hub and no profile channel there is nobody to hand the documents to, and the
    # round trip to every actor is pure cost — so it must not happen at all.
    drain_worker_metrics([handle], None, None)
    assert handle._documents == [_doc("sort")], "the actor should not have been asked"


def test_a_malformed_document_does_not_lose_the_others(monkeypatch):
    install_fake_ray(monkeypatch)

    out: list[dict] = []
    drain_worker_metrics([_Handle(["not json", _doc("distinct")])], None, out)
    assert [d["ops"][0]["kind"] for d in out] == ["distinct"]


def test_the_hub_learns_from_a_flight_stage(monkeypatch):
    install_fake_ray(monkeypatch)
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend

    hub = MetadataHub(InProcessBackend())
    drain_worker_metrics([_Handle([_doc("sort"), _doc("hash_join")])], hub)
    # The point of the whole path: the operators a distributed run executed become the
    # observations Kyber calibrates its cost model from on the next run.
    assert {"sort", "hash_join"} <= set(hub.op_stats_by_kind())


class _Buffered:
    """A worker that keeps its documents until drained, as a reused fleet actor does."""

    def __init__(self, documents: list[str]) -> None:
        self.held = list(documents)
        self.poisoned: list[int | None] = []
        self.drain_metrics = self

    def remote(self, plan: int | None = None, poison: bool = False):
        def drain():
            out, self.held = self.held, []
            if poison:
                self.poisoned.append(plan)
            return out

        return drain


def _in_query(monkeypatch, plan: int = 7) -> None:
    """A stage of the query with plan id `plan` is in flight on the driver."""
    monkeypatch.setattr(plan_id, "query_plan_id", lambda: plan)
    monkeypatch.setattr(flight_worker, "current_plan_id", lambda: plan)


def test_a_failed_stage_is_drained_but_not_learned(monkeypatch):
    install_fake_ray(monkeypatch)
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend

    hub = MetadataHub(InProcessBackend())
    worker = _Buffered([_doc("sort"), _doc("hash_join")])
    out: list[dict] = []
    _in_query(monkeypatch)
    drain_worker_metrics([worker], hub, out, failed=True)
    # What finished in a failed stage is what fitted: learning it alone fits the models below
    # the shapes that fail. The profile still shows what the workers did.
    assert not hub.op_stats_by_kind()
    assert [d["ops"][0]["kind"] for d in out] == ["sort", "hash_join"]
    assert worker.held == []
    assert worker.poisoned == [7], "the failed query's late reports were not refused"


def test_a_failed_stage_is_drained_even_with_nothing_to_record_into(monkeypatch):
    install_fake_ray(monkeypatch)

    worker = _Buffered([_doc("window")])
    drain_worker_metrics([worker], None, None, failed=True)
    # A reused fleet keeps a document until the next drain, so one left here would be
    # recorded by the next stage on these workers as that stage's own.
    assert worker.held == []


def test_a_finished_stage_poisons_nothing(monkeypatch):
    install_fake_ray(monkeypatch)

    worker = _Buffered([_doc("sort")])
    _in_query(monkeypatch)
    drain_worker_metrics([worker], None, [])
    assert worker.poisoned == []


def test_a_settled_failure_poisons_nothing(monkeypatch):
    """A declined broadcast waited for its probes, so the shuffle after it may still learn."""
    install_fake_ray(monkeypatch)

    worker = _Buffered([_doc("hash_join")])
    _in_query(monkeypatch)
    drain_worker_metrics([worker], None, [], failed=True, settled=True)
    assert worker.held == []
    assert worker.poisoned == []


def test_a_failed_query_reports_nothing_after_its_drain():
    buffer = MetricsBuffer(16)
    still_fetching = buffer.sink(7)  # a reducer of the failed query, still reading its input
    buffer.sink(7)(_doc("sort"))
    buffer.sink(8)(_doc("window"))  # another query sharing the fleet
    assert buffer.drain(7, poison=True) == [_doc("sort")]
    still_fetching(_doc("hash_join"))
    buffer.sink(7)(_doc("distinct"))  # one that was still queued when the stage failed
    assert buffer.drain(7) == []
    assert buffer.drain(8) == [_doc("window")]


def test_a_drain_takes_only_its_own_querys_documents():
    buffer = MetricsBuffer(16)
    buffer.sink(7)(_doc("sort"))
    buffer.sink(8)(_doc("window"))
    assert buffer.drain(8) == [_doc("window")]
    assert buffer.drain(7) == [_doc("sort")]


def test_without_a_poison_a_late_report_is_kept():
    """The control: only a failed query's drain refuses, so a finished stage loses nothing."""
    buffer = MetricsBuffer(16)
    late = buffer.sink(7)
    assert buffer.drain(7) == []
    late(_doc("sort"))
    assert buffer.drain(7) == [_doc("sort")]


def test_the_buffer_keeps_the_newest_documents():
    buffer = MetricsBuffer(2)
    for kind in ("sort", "window", "distinct"):
        buffer.sink(1)(_doc(kind))
    assert buffer.drain(1) == [_doc("window"), _doc("distinct")]


def test_a_dropped_document_still_costs_its_query_what_it_cost():
    """The engine counts metered CPU as reported, so dropping the document would lose it."""

    def spent(cpu: int) -> str:
        return json.dumps({"ops": [{"kind": "sort"}], "query": {"cpu_ns": cpu, "wall_ns": 1}})

    def total(documents: list[str]) -> int:
        return sum(json.loads(d)["query"]["cpu_ns"] for d in documents)

    buffer = MetricsBuffer(2)
    for _ in range(100):
        buffer.sink(1)(spent(10))
    buffer.sink(2)(spent(7))  # evicts one of query 1's, and costs it nothing
    first = buffer.drain(1)
    assert total(first) == 1000
    assert json.loads(first[-1])["ops"] == [], "a dropped operator must not be learned from"
    assert total(buffer.drain(2)) == 7
    assert buffer.drain(1) == []

    late = buffer.sink(1)
    buffer.drain(1, poison=True)
    late(spent(10))
    assert total(buffer.drain(1)) == 10
