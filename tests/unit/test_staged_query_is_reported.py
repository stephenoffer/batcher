"""A query run stage by stage starts, ends and reports its cost like any other.

The staged route returned before the reporting the one-shot route runs under, so the large
joins it exists for reached no progress bar, event log, dashboard or metrics export.
"""

from __future__ import annotations

import pytest

import batcher as bt
from batcher import col
from batcher._internal import events

pytestmark = pytest.mark.unit


@pytest.fixture
def seen():
    log: list = []
    unsubscribe = events.subscribe(
        lambda e: log.append(e) if e.kind in (events.QUERY_START, events.QUERY_END) else None
    )
    yield log
    unsubscribe()


def _query():
    n = 300_000
    ds = bt.from_pydict({"k": [i % 1000 for i in range(n)], "v": list(range(n))})
    totals = ds.group_by("k").agg(s=col("v").sum())
    return ds.join(totals, on="k").group_by("k").agg(n=col("s").count())


@pytest.mark.parametrize("adaptive", [False, True])
def test_a_query_reports_once_whichever_route_runs_it(seen, adaptive):
    rows = _query().collect(adaptive=adaptive, distributed=False).num_rows
    assert [e.kind for e in seen] == [events.QUERY_START, events.QUERY_END]
    assert seen[0].fields.get("query_id") == seen[1].fields.get("query_id")
    assert seen[1].fields["rows"] == rows == 1000
    assert seen[1].fields["usage"]["cpu_ms"] > 0


def test_a_staged_query_that_fails_is_closed_out(seen, monkeypatch):
    from batcher.api.adaptive import staging

    def fails(*_args, **_kwargs):
        raise RuntimeError("stage lost")

    monkeypatch.setattr(staging, "_run_stage", fails)
    with pytest.raises(RuntimeError, match="stage lost"):
        _query().collect(adaptive=True, distributed=False)
    assert [e.kind for e in seen] == [events.QUERY_START, events.QUERY_END]
    assert seen[1].fields["ok"] is False
