"""Every way of running a query starts, ends and reports its cost.

The staged route and an explicit `spill=True` both returned before the reporting the one-shot
route runs under, so they reached no progress bar, event log, dashboard or metrics export.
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


def test_an_explicit_spill_reports_its_cost_and_what_it_wrote(seen):
    n = 300_000
    ds = bt.from_pydict({"k": list(range(n)), "v": list(range(n))})
    rows = ds.group_by("k").agg(s=col("v").sum()).collect(spill=True, distributed=False).num_rows
    assert [e.kind for e in seen] == [events.QUERY_START, events.QUERY_END]
    assert seen[1].fields["rows"] == rows == n
    assert seen[1].fields["usage"]["cpu_ms"] > 0


def test_an_explicit_spill_with_no_out_of_core_path_still_answers_and_reports(seen):
    ds = bt.from_pydict({"v": [3, 1, 2]}).map_batches(lambda batch: batch)
    assert ds.collect(spill=True, distributed=False).num_rows == 3
    assert [e.kind for e in seen] == [events.QUERY_START, events.QUERY_END]


def test_a_device_run_reports_what_its_workers_spent(seen, monkeypatch):
    import json

    import pyarrow as pa

    from batcher.api.terminal import gpu_backend
    from batcher.dist.executors.ray_runtime import task_cost

    def on_device(*_args, **_kwargs):
        cost = task_cost.ProcessCost()
        with cost.call():
            sum(range(200_000))
        task_cost.query_metrics_out().append(json.loads(cost.take()))
        return pa.table({"v": [1, 2]})

    monkeypatch.setattr(gpu_backend, "try_gpu_collect", on_device)
    assert bt.from_pydict({"v": [1, 2]}).filter(col("v") > 0).collect(backend="gpu").num_rows == 2
    assert seen[-1].fields["shortcut"] == "gpu"
    assert seen[-1].fields["usage"]["cpu_ms"] > 0


def test_a_staged_query_that_fails_is_closed_out(seen, monkeypatch):
    from batcher.api.adaptive import staging

    def fails(*_args, **_kwargs):
        raise RuntimeError("stage lost")

    monkeypatch.setattr(staging, "_run_stage", fails)
    with pytest.raises(RuntimeError, match="stage lost"):
        _query().collect(adaptive=True, distributed=False)
    assert [e.kind for e in seen] == [events.QUERY_START, events.QUERY_END]
    assert seen[1].fields["ok"] is False
