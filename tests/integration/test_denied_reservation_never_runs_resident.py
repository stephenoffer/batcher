"""A denied memory reservation never runs the plan resident without a lease (M1).

On a three-row sort, the sources were resolved into memory, the 24-byte reservation was then
denied, the spill retry declined, and the plan ran resident anyway, inside the `with` whose
grant had just said no. The sort came back correct, which is why nothing noticed: this was a
control-flow defect, injected here, not an out-of-memory.

A denial now leads to the out-of-core retry or to a refusal, and the sources are not read
until the reservation is decided. The one exception is the admission contract's: an estimate
that rests on a guess never fails a query, so a guessed estimate still runs as before.
"""

from __future__ import annotations

import contextlib
import importlib
import re

import pytest

import batcher as bt
from batcher import carbonite
from batcher._internal.errors import MemoryBudgetExceededError

pytestmark = pytest.mark.integration

relational = importlib.import_module("batcher.api.orchestration.run.relational")


@pytest.fixture
def denied(monkeypatch):
    """Deny every reservation, decline the spill retry, and record what reads the sources."""
    calls = {"resolved": 0, "reserved": 0, "executed": 0}

    @contextlib.contextmanager
    def deny(self, m_bytes):
        calls["reserved"] += 1
        yield False

    resolve = relational.resolve_sources
    execute = relational._execute_in_memory

    def counted_resolve(*args, **kwargs):
        calls["resolved"] += 1
        return resolve(*args, **kwargs)

    def counted_execute(*args, **kwargs):
        calls["executed"] += 1
        return execute(*args, **kwargs)

    monkeypatch.setattr(carbonite.ResourceManager, "reserve", deny)
    monkeypatch.setattr(relational, "measured_spill_collect", lambda *a, **k: None)
    monkeypatch.setattr(relational, "resolve_sources", counted_resolve)
    monkeypatch.setattr(relational, "_execute_in_memory", counted_execute)
    return calls


def _sort():
    return bt.from_pydict({"x": [3, 1, 2]}).sort("x")


def test_a_denied_reservation_is_refused_rather_than_run_resident(denied, monkeypatch):
    monkeypatch.setattr(carbonite.ResourceManager, "estimate_is_advisory", lambda self, p: False)
    with pytest.raises(MemoryBudgetExceededError, match="reservation"):
        _sort().collect(distributed=False)
    assert denied["reserved"] == 1, "the run never reached the reservation it is about"
    assert denied["executed"] == 0, "the plan ran resident with the reservation denied"
    assert denied["resolved"] == 0, "the sources were read before the reservation was decided"


def test_the_refusal_says_what_was_needed_where_and_against_what(denied, monkeypatch):
    # A6: the refusal is the one report a user has when profiling is off, so it carries what
    # the plan needed, the operator that binds that figure and what it was sized from, the
    # budget it was refused against and how much of it other work held, and the settings that
    # change the outcome.
    monkeypatch.setattr(carbonite.ResourceManager, "estimate_is_advisory", lambda self, p: False)
    with pytest.raises(MemoryBudgetExceededError) as refused:
        _sort().collect(distributed=False)
    text = str(refused.value)
    assert re.search(r"needs an estimated [\d,]+ bytes", text), text
    assert re.search(r"the largest share at Sort#\d+, sized from \w+ statistics", text), text
    assert re.search(r"budget is [\d,]+ bytes, of which [\d,]+ were held by other work", text), text
    assert "memory.max_memory_bytes" in text


def test_a_guessed_estimate_still_runs_as_before(denied, monkeypatch):
    # The admission contract: a guess never fails a legitimate query.
    monkeypatch.setattr(carbonite.ResourceManager, "estimate_is_advisory", lambda self, p: True)
    assert _sort().collect(distributed=False)["x"].to_pylist() == [1, 2, 3]
    assert denied["executed"] == 1


def test_a_granted_reservation_resolves_and_runs(monkeypatch):
    # The control: without the denial the same query resolves its sources once and runs.
    calls = []
    resolve = relational.resolve_sources
    monkeypatch.setattr(
        relational, "resolve_sources", lambda *a, **k: calls.append(1) or resolve(*a, **k)
    )
    assert _sort().collect(distributed=False)["x"].to_pylist() == [1, 2, 3]
    assert calls == [1]


def test_an_exactly_sized_sort_is_enforced_by_the_real_rule(denied, monkeypatch):
    # Not injected: a three-row in-memory sort is sized from an exact row count, so the real
    # rule calls its estimate enforced, and the denial refuses.
    seen: list[bool] = []
    rule = carbonite.ResourceManager.estimate_is_advisory
    monkeypatch.setattr(
        carbonite.ResourceManager,
        "estimate_is_advisory",
        lambda self, p: seen.append(rule(self, p)) or seen[-1],
    )
    with pytest.raises(MemoryBudgetExceededError):
        _sort().collect(distributed=False)
    assert seen == [False]
