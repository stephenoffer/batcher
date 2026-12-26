"""The execution record says which way each stage ran, not which way the plan asked for.

Audit item A1. A broadcast join whose build side turned out too large was abandoned for a
co-partition shuffle, and nothing recorded that the broadcast had been tried, what it cost,
or that the shuffle -- not the planned broadcast -- produced the result. Every measurement
the query left behind was filed under the plan. These tests hold both distributed join paths
to the acceptance: a declined broadcast followed by a shuffle emits one winning attempt and
a separately costed decline, under one query and one stage, with distinct attempt ids.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal import events
from batcher.carbonite.resilience.lineage import SourcePlacement
from batcher.core import executor
from batcher.core.runtime import query_scope
from batcher.dist import flight_join
from batcher.dist.executors import join as dist_join
from batcher.plan.execution import (
    AttemptSeries,
    current_attempt_id,
    execution_scope,
    reported_query_id,
    stage_id_of,
)
from batcher.plan.execution import attempts as attempts_mod

pytestmark = pytest.mark.unit


class _Clock:
    """A `perf_counter` that moves only when a stub says the work took time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def spend(self, ms: float) -> None:
        self.now += ms / 1000.0


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(attempts_mod, "time", SimpleNamespace(perf_counter=fake))
    return fake


@pytest.fixture
def attempts():
    """The `detail` of every attempt decision published while the test runs, in order."""
    seen: list[dict] = []

    def sink(event: events.Event) -> None:
        if event.kind == events.DECISION and event.fields.get("category") == "attempt":
            seen.append(event.fields["detail"])

    off = events.subscribe(sink)
    yield seen
    off()


def _join(strategy: str):
    left = bt.from_pydict({"k": [1, 2], "a": [1, 2]})
    right = bt.from_pydict({"k": [1, 2], "b": [3, 4]})
    return dataclasses.replace(left.join(right, on="k")._plan, strategy=strategy)


def _assert_decline_then_win(attempts: list[dict], reason: str) -> None:
    declined, won = attempts
    assert (declined["attempt"], declined["dispatched"], declined["outcome"]) == (
        1,
        "broadcast",
        "declined",
    )
    assert declined["reason"] == reason
    assert declined["completed"] == ""
    assert (won["attempt"], won["dispatched"], won["outcome"], won["completed"]) == (
        2,
        "hash",
        "won",
        "hash",
    )
    # Separately costed: each attempt carries the time spent inside it, not the stage's total.
    assert (declined["elapsed_ms"], won["elapsed_ms"]) == (pytest.approx(5.0), pytest.approx(7.0))
    assert declined["planned"] == won["planned"] == "broadcast"
    assert declined["query_id"] == won["query_id"] == "evt-1"
    assert declined["stage_id"] == won["stage_id"]
    assert declined["attempt_id"] != won["attempt_id"]


def test_a_declined_broadcast_then_shuffle_is_two_attempts_on_the_batch_path(
    monkeypatch, clock, attempts
):
    answer = pa.table({"k": [1]})

    def declined_broadcast(*_args, **_kwargs):
        clock.spend(5.0)

    def shuffle(*_args, **_kwargs):
        clock.spend(7.0)
        return answer

    monkeypatch.setattr(dist_join, "broadcast_probe_join", declined_broadcast)
    monkeypatch.setattr(dist_join, "_shuffle_join", shuffle)
    with events.query_scope("evt-1"):
        assert dist_join._distributed_join([], _join("broadcast"), [], 2) is answer
    _assert_decline_then_win(attempts, "the build side was empty or over the broadcast budget")


def test_a_declined_broadcast_then_shuffle_is_two_attempts_on_the_flight_path(
    monkeypatch, clock, attempts
):
    answer = pa.table({"k": [1]})

    def declined_broadcast(*_args, **_kwargs):
        clock.spend(5.0)

    def shuffle(*_args, **_kwargs):
        clock.spend(7.0)
        return answer

    monkeypatch.setattr(flight_join, "execute_broadcast_join_flight", declined_broadcast)
    monkeypatch.setattr(flight_join, "_co_partition_join", shuffle)
    with events.query_scope("evt-1"):
        assert flight_join.execute_join_flight([], _join("broadcast"), [], 2) is answer
    _assert_decline_then_win(
        attempts, "its measured check declined (build side, budget or probe size)"
    )


def test_a_broadcast_that_answers_is_the_only_attempt(monkeypatch, attempts):
    answer = pa.table({"k": [1]})
    monkeypatch.setattr(dist_join, "broadcast_probe_join", lambda *_a, **_k: answer)
    monkeypatch.setattr(dist_join, "_shuffle_join", lambda *_a, **_k: pytest.fail("shuffled"))
    assert dist_join._distributed_join([], _join("broadcast"), [], 2) is answer
    assert [(a["dispatched"], a["outcome"]) for a in attempts] == [("broadcast", "won")]


def test_a_join_planned_as_a_shuffle_records_one_attempt(monkeypatch, attempts):
    answer = pa.table({"k": [1]})
    monkeypatch.setattr(dist_join, "_shuffle_join", lambda *_a, **_k: answer)
    assert dist_join._distributed_join([], _join("hash"), [], 2) is answer
    assert [(a["planned"], a["dispatched"], a["outcome"]) for a in attempts] == [
        ("hash", "hash", "won")
    ]


def test_a_raising_attempt_is_recorded_failed_and_the_error_propagates(attempts):
    series = AttemptSeries("join-x", "join_strategy", planned="hash")
    with pytest.raises(RuntimeError, match="worker lost"), series.attempt("hash"):
        raise RuntimeError("worker lost")
    assert [(a["outcome"], a["completed"]) for a in attempts] == [("failed", "")]
    assert [a.outcome for a in series.attempts] == ["failed"]


def test_the_attempt_id_is_ambient_only_while_the_attempt_runs():
    series = AttemptSeries("join-x", "join_strategy", planned="hash")
    assert current_attempt_id() == ""
    with series.attempt("hash"):
        inside = current_attempt_id()
    assert current_attempt_id() == ""
    assert inside == series.attempts[0].attempt_id != ""


def test_feedback_recorded_inside_an_attempt_carries_the_query_and_attempt():
    rows = []
    sink = SimpleNamespace(record=rows.append)
    op = {"op_id": 0, "kind": "scan", "rows_in": 4, "rows_out": 4, "elapsed_ns": 1_000}

    def record() -> None:
        executor._record_one(sink, op, 4, [], "machine", 0.0, 0, utilization=0.0, query={})

    record()
    series = AttemptSeries("join-x", "join_strategy", planned="hash")
    with execution_scope("q-1"), series.attempt("hash"):
        record()
    assert [(r.query_id, r.attempt_id) for r in rows] == [
        ("", ""),
        ("q-1", series.attempts[0].attempt_id),
    ]


def test_the_event_log_id_wins_and_the_runtime_id_is_the_fallback():
    with execution_scope("q-1") as reported:
        assert reported == reported_query_id() == "q-1"
        # A terminal op is one execution however many relational runs it makes.
        with execution_scope("q-2") as nested:
            assert nested == "q-1"
    with events.query_scope("evt-1"), execution_scope("q-1") as reported:
        assert reported == reported_query_id() == "evt-1"
    assert reported_query_id() == ""


def test_the_runtime_query_scope_opens_the_execution():
    with query_scope() as runtime_id:
        assert runtime_id.startswith("q-")
        assert reported_query_id() == runtime_id
    assert reported_query_id() == ""


def test_a_relocation_advances_the_placement_epoch_of_later_attempts():
    series = AttemptSeries("join-x", "join_strategy", planned="hash")
    placement = SourcePlacement(4)
    placement.relocate(0, 1)  # outside an execution there is nothing to advance
    with execution_scope("q-1"):
        with series.attempt("hash"):
            pass
        placement.relocate(2, 3)
        with series.attempt("hash"):
            pass
    assert [a.placement_epoch for a in series.attempts] == [0, 1]
    assert [a.attempt for a in series.attempts] == [1, 2]


def test_a_stage_id_names_what_the_stage_computes():
    # The same join in the next run of the query keeps its id...
    first = stage_id_of("join", _join("hash").to_ir())
    assert first == stage_id_of("join", _join("hash").to_ir())
    assert first.startswith("join-")
    # ...and the two joins of one query do not share one: they read different sources.
    a = bt.from_pydict({"k": [1], "a": [1]})
    b = bt.from_pydict({"k": [1], "b": [2]})
    c = bt.from_pydict({"k": [1], "c": [3]})
    outer = a.join(b, on="k").join(c, on="k")._plan
    assert stage_id_of("join", outer.to_ir()) != stage_id_of("join", outer.left.to_ir())
