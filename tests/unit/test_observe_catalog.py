"""The run catalog: what a run is reduced to, how runs roll up, and how thousands are searched.

The dashboard answers from this index rather than from full documents, so a mistake here is a
mistake on every page: a filter that hides the failed run, a pipeline called healthy because an
old run was, a warning raised on nothing.
"""

from __future__ import annotations

import json
import re
import time

import pytest

from batcher.observe.catalog import Catalog, Feed, RunSummary, SavedRuns
from batcher.observe.catalog.filters import PIPELINE_FIELDS, RUN_FIELDS, describe_fields, parse
from batcher.observe.catalog.findings import RULES, estimate_miss, find_problems
from batcher.observe.catalog.names import name_plan
from batcher.observe.catalog.pages import (
    Ask,
    home,
    open_problems,
    pipelines_page,
    problems_page,
    repeated_problems,
    runs_page,
    search,
)
from batcher.observe.catalog.summary import summarize
from batcher.observe.pipelines import PipelineRegistry

pytestmark = pytest.mark.unit


def _run(i: int, pipeline: str = "p", status: str = "done", **facts) -> RunSummary:
    made = {"started": 1000.0 + i, "duration": 100.0, "title": f"Read {pipeline}", "named": True}
    run = RunSummary(id=f"r{i}", pipeline=pipeline, status=status, **{**made, **facts})
    if status == "failed":
        run.problems = find_problems(
            {"status": "failed", "error": run.error or "Boom: no", "duration": run.duration}, []
        )
    run.index()
    return run


@pytest.fixture
def catalog(tmp_path):
    return Catalog(PipelineRegistry(tmp_path / "pipelines.json"))


def _ids(page):
    return [row["id"] for row in page["rows"]]


def _op(kind="scan", rows=10, **fields):
    base = {"op_id": 0, "depth": 0, "kind": kind, "detail": "", "measured": True}
    return {**base, "rows_in": rows, "rows_out": rows, "elapsed_ms": 50.0, "threads": 1, **fields}


def _finished(profile=None, **fields):
    base = {"id": "x", "signature": "p", "status": "done", "started": 1.0, "duration": 60.0}
    return {**base, "rows": 1, "error": "", "label": "", "profile": profile or {}, **fields}


# --- names --------------------------------------------------------------------------------------


def test_a_pipeline_is_named_for_what_it_reads_and_does():
    ir = {
        "op": "aggregate",
        "group_keys": [{"alias": "region"}],
        "aggregates": [{"func": "sum", "alias": "revenue"}],
        "input": {"op": "scan", "source_id": 0},
    }
    title, _ = name_plan(ir, [], "aggregate")
    assert "region" in title


def test_pipelines_built_from_different_functions_are_told_apart():
    ops = [{"kind": "MapBatches"}, {"kind": "Scan"}]
    first, second = (name_plan(None, ops, "map_batches", [f]) for f in ("embed", "score"))
    assert first != second
    assert "embed" in " ".join(first)


# --- search -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", {"r1", "r2", "r3"}),
        ("orders", {"r1", "r2"}),
        ("ORDERS status:failed", {"r2"}),
        ("-status:failed", {"r1", "r3"}),
        ("duration:>1s", {"r2"}),
        ("duration:>=1.5s", {"r2"}),
        ("duration:<1s", {"r1", "r3"}),
        ("duration:100ms", {"r1", "r3"}),
        ("memory:>1GB", {"r3"}),
        ("memory:>1.9GiB", {"r3"}),
        ("memory:>2GiB", set()),
        ("read:>1M", {"r1"}),
        ('label:"nightly load"', {"r3"}),
        ("source:orders column:revenue", {"r1"}),
        ("warning:failed", {"r2"}),
        ("warning:critical", {"r2"}),
        ("warning:none", {"r1", "r3"}),
        ("error:memory", {"r2"}),
        ("orders -error:memory", {"r1"}),
        ('"read orders"', {"r1", "r2"}),
    ],
)
def test_a_search_finds_exactly_the_runs_it_describes(catalog, text, expected):
    catalog.add(
        [
            _run(1, "orders", sources=("s3://x/orders",), columns=("revenue",), read=2_000_000),
            _run(2, "orders", "failed", duration=1500.0, error="MemoryError: out of memory"),
            _run(3, "users", label="nightly load", memory=2 * 1024**3),
        ]
    )
    page = runs_page(catalog, Ask(text=text))
    assert set(_ids(page)) == expected
    assert page["matched"] == len(expected)
    assert page["errors"] == []


def test_an_unknown_measurement_matches_neither_side_of_a_comparison(catalog):
    catalog.add([_run(1, memory=None)])
    assert _ids(runs_page(catalog, Ask(text="memory:>0"))) == []
    assert _ids(runs_page(catalog, Ask(text="memory:<1GB"))) == []


@pytest.mark.parametrize("text", ["nope:1", "duration:", "duration:fast", "status:meh"])
def test_a_filter_that_makes_no_sense_is_explained_and_does_not_empty_the_page(catalog, text):
    catalog.add([_run(1)])
    page = runs_page(catalog, Ask(text=text))
    assert len(page["errors"]) == 1
    assert _ids(page) == ["r1"]


@pytest.mark.parametrize("fields", [RUN_FIELDS, PIPELINE_FIELDS])
def test_every_filter_offered_is_one_that_works(fields):
    offered = describe_fields(fields)
    assert offered
    for field in offered:
        for value in field["values"] or [field["hint"]]:
            assert not parse(f'{field["name"]}:"{value}"', fields).errors, (field, value)


# --- lists --------------------------------------------------------------------------------------


def test_sorting_puts_what_was_not_measured_last_in_both_directions(catalog):
    catalog.add([_run(1, cpu=5.0), _run(2), _run(3, cpu=9.0)])
    assert _ids(runs_page(catalog, Ask(sort="cpu"))) == ["r1", "r3", "r2"]
    assert _ids(runs_page(catalog, Ask(sort="-cpu"))) == ["r3", "r1", "r2"]


def test_an_unknown_sort_falls_back_to_newest_first(catalog):
    catalog.add([_run(1), _run(2)])
    assert _ids(runs_page(catalog, Ask(sort="problems"))) == ["r2", "r1"]


def test_paging_covers_every_run_exactly_once(catalog):
    catalog.add([_run(i) for i in range(25)])
    pages = [_ids(runs_page(catalog, Ask(offset=o, limit=10))) for o in (0, 10, 20)]
    assert [len(p) for p in pages] == [10, 10, 5]
    assert len({i for p in pages for i in p}) == 25


def test_a_time_span_keeps_the_runs_that_started_in_it(catalog):
    now = time.time()
    catalog.add([_run(1, started=now - 7200), _run(2, started=now - 60)])
    assert _ids(runs_page(catalog, Ask(last_seconds=3600))) == ["r2"]
    assert _ids(runs_page(catalog, Ask(until=now - 3600))) == ["r1"]


def test_the_chart_counts_every_run_when_there_are_too_many_to_draw(catalog):
    catalog.add([_run(i, status="failed" if i % 10 == 0 else "done") for i in range(1000)])
    chart = runs_page(catalog, Ask())["chart"]
    assert "points" not in chart
    assert sum(b[1] for b in chart["bars"]) == 1000
    assert sum(b[2] for b in chart["bars"]) == 100


# --- the usual time ----------------------------------------------------------------------------


def test_a_run_is_compared_with_the_runs_before_it_whatever_order_they_arrive_in(catalog):
    runs = [_run(i, duration=100.0) for i in range(5)] + [_run(5, duration=900.0)]
    catalog.add([runs[5], *runs[:5][::-1]])
    slow = catalog.get("r5")
    assert (slow.usual, slow.peers, slow.ratio) == (100.0, 5, 9.0)
    assert [p["rule"] for p in slow.problems] == ["slower"]
    assert catalog.get("r0").usual is None


@pytest.mark.parametrize(("peers", "duration"), [(2, 900.0), (5, 140.0), (5, 199.0)])
def test_too_few_runs_or_too_small_a_change_is_not_called_slow(catalog, peers, duration):
    catalog.add([_run(i) for i in range(peers)] + [_run(9, duration=duration)])
    assert catalog.get("r9").problems == []


def test_failed_runs_do_not_count_toward_the_usual_time(catalog):
    catalog.add([_run(i, status="failed", duration=1.0) for i in range(5)])
    catalog.add([_run(9, duration=900.0)])
    assert catalog.get("r9").usual is None


# --- pipelines ---------------------------------------------------------------------------------


def test_a_pipeline_is_failing_exactly_while_its_last_finished_run_failed(catalog):
    catalog.add([_run(1), _run(2, status="failed")])
    assert catalog.pipeline("p").status == "failing"
    catalog.add([_run(3)])
    pipeline = catalog.pipeline("p")
    assert (pipeline.status, pipeline.runs, pipeline.failed) == ("ok", 3, 1)
    assert pipeline.problems == []
    catalog.add([_run(4, status="running")])
    assert catalog.pipeline("p").status == "running"


def test_a_failed_run_does_not_erase_what_a_finished_one_said_about_the_plan(catalog):
    catalog.add([_run(1, steps=("join",), columns=("a",))])
    catalog.add([_run(2, status="failed", title="Join", named=False)])
    pipeline = catalog.pipeline("p")
    assert (pipeline.title, pipeline.steps, pipeline.columns) == ("Read p", ("join",), ("a",))


def test_a_pipeline_whose_runs_aged_out_is_still_listed_and_searchable(tmp_path):
    catalog = Catalog(PipelineRegistry(tmp_path / "p.json"), max_runs=2)
    catalog.add([_run(1, "old")])
    catalog.add([_run(2, "new"), _run(3, "new")])
    assert catalog.get("r1") is None
    assert catalog.pipeline("old").status == "idle"
    assert _ids(pipelines_page(catalog, Ask(text="read old"))) == ["old"]
    assert [p["id"] for p in search(catalog, "old")["pipelines"]] == ["old"]


def test_replacing_a_running_run_leaves_one_run(catalog):
    catalog.add([_run(1, status="running")])
    catalog.add([_run(1)])
    assert [r.status for r in catalog.runs("p")] == ["done"]


# --- warnings ----------------------------------------------------------------------------------


def test_warnings_describe_the_newest_run_unless_every_run_is_asked_for(catalog):
    catalog.add([_run(1, status="failed"), _run(2), _run(3, "q", "failed")])
    now = problems_page(catalog)["rules"]
    assert [(r["rule"], r["pipelines"], r["runs"]) for r in now] == [("failed", 1, 1)]
    ever = problems_page(catalog, every_run=True)["rules"]
    assert [(r["rule"], r["pipelines"], r["runs"]) for r in ever] == [("failed", 2, 2)]


def test_muting_a_rule_takes_a_pipeline_off_the_front_page_but_not_off_the_list(catalog):
    catalog.add([_run(1, "a", "failed"), _run(2, "b", "failed")])
    assert open_problems(catalog) == 2
    catalog.registry.set_meta("a", muted=["failed"])
    assert open_problems(catalog) == 1
    assert [p["id"] for p in home(catalog)["needs"]] == ["b"]
    rule = problems_page(catalog)["rules"][0]
    assert (rule["pipelines"], rule["open"]) == (2, 1)
    catalog.registry.set_meta("*", muted=["failed"])
    assert open_problems(catalog) == 0
    assert problems_page(catalog)["rules"][0]["muted"] is True


def test_a_muted_pipeline_is_still_listed_when_many_others_are_open(catalog):
    """Otherwise there would be no way to unmute it."""
    catalog.add([_run(i, f"p{i}", "failed") for i in range(60)])
    catalog.registry.set_meta("p0", muted=["failed"])
    (rule,) = problems_page(catalog, limit=50)["rules"]
    assert (rule["pipelines"], rule["open"], len(rule["affected"])) == (60, 59, 51)
    assert [a["pipeline"] for a in rule["affected"] if a["muted"]] == ["p0"]


def test_a_repeated_warning_says_how_many_runs_had_it(catalog):
    catalog.add([_run(i, status="failed" if i in (1, 3) else "done") for i in range(5)])
    (found,) = repeated_problems(catalog, "p")
    assert (found["rule"], found["count"], found["of"]) == ("failed", 2, 5)


_GPU = {"rule": "gpu-starved", "severity": "critical", "evidence": "idle", "action": "do this"}

#: One run for each rule, holding exactly the measurement that rule is about.
_RAISED_BY = {
    "failed": {"status": "failed", "error": "ValueError: bad\nmore"},
    "spill": {"profile": {"ops": [_op("sort", spilled=True, spill_bytes=2048)]}},
    "memory": {
        "profile": {"memory_budget_bytes": 100, "usage": {"peak_rss_bytes": 90}, "ops": [_op()]}
    },
    "estimate": {"profile": {"ops": [_op(rows=1_000_000, est_rows=10)]}},
    "cores": {
        "profile": {
            "ops": [_op()],
            "decisions": [{"summary": "fan-out reduced 16 -> 4 cores: host load"}],
        }
    },
    "untimed": {"duration": 1000.0, "profile": {"ops": [_op(elapsed_ms=1.0)]}},
    "dropped": {"live": {"skipped": {"total": 3, "by_reason": {"decode": 3}}}},
    "workers": {"live": {"recovery": {"workers_lost": 1}}},
}


@pytest.mark.parametrize("rule", _RAISED_BY)
def test_each_warning_is_raised_by_its_own_measurement_and_nothing_else(rule):
    found = find_problems(_finished(**_RAISED_BY[rule]), [])
    assert [f["rule"] for f in found] == [rule]
    assert all(found[0][k] for k in ("short", "text", "severity"))


def test_every_warning_is_covered_by_a_test_here_or_by_the_engines_own_rules():
    from batcher.observe.catalog import findings

    assert set(_RAISED_BY) | {"slower"} | findings._ENGINE_RULES == set(RULES)
    (found,) = find_problems(_finished({"ops": [_op()]}), [_GPU])
    assert (found["rule"], found["text"], found["hint"]) == ("gpu-starved", "idle", "do this")


def test_a_healthy_run_raises_nothing():
    ops = [_op("sort", est_rows=10, spilled=False)]
    healthy = {"ops": ops, "memory_budget_bytes": 100, "usage": {"peak_rss_bytes": 50}}
    assert find_problems(_finished(healthy), []) == []


def test_an_estimate_is_blamed_on_the_step_it_starts_at():
    ops = [
        _op("project", 1_000_000, est_rows=10, op_id=0, depth=0),
        _op("filter", 1_000_000, est_rows=10, op_id=1, depth=1),
        _op("scan", 1_000_000, est_rows=1_000_000, op_id=2, depth=2),
    ]
    (found,) = find_problems(_finished({"ops": ops}), [])
    assert found["op"] == 1


def test_a_miss_is_the_same_size_in_either_direction():
    assert estimate_miss(_op(rows=100, est_rows=10)) == estimate_miss(_op(rows=10, est_rows=100))
    assert estimate_miss(_op(rows=0, est_rows=0)) == 1.0


def test_a_saved_run_is_not_blamed_for_this_machine(monkeypatch):
    here = [{**_GPU, "rule": "core-budget-mismatch", "severity": "warning"}]
    monkeypatch.setattr("batcher.observe.catalog.summary.derive_insights", lambda _p: here)
    assert summarize(_finished({"ops": [_op()]})).problems
    assert not summarize(_finished({"ops": [_op()]}, saved=True)).problems


# --- runs on disk ------------------------------------------------------------------------------


def _save(folder, query_id, **document):
    folder.mkdir(exist_ok=True)
    made = {"total_ms": 5.0, "rows": 1, "ops": [_op()], "signature": "p", "started_wall": 9.0}
    (folder / f"{query_id}.json").write_text(json.dumps({**made, **document}))


def test_runs_of_other_processes_appear_once_and_newest_first(tmp_path, catalog):
    folder = tmp_path / "logs"
    feed = Feed(catalog, SavedRuns(folder))
    feed.read_saved()  # nothing has been saved yet, not even the directory
    assert feed.loading is False
    _save(folder, "20260101-000000-1-000001", started_wall=1.0)
    _save(folder, "20260102-000000-1-000002", started_wall=2.0, error="E: x")
    feed.read_saved()
    feed.read_saved()
    assert [(r.id[-1], r.status, r.saved) for r in catalog.runs()] == [
        ("2", "failed", True),
        ("1", "done", True),
    ]


def test_a_damaged_document_costs_only_its_own_run(tmp_path, catalog):
    folder = tmp_path / "logs"
    _save(folder, "20260101-000000-1-000001")
    _save(folder, "20260101-000000-1-000002", ops="not a list", total_ms="x")
    (folder / "20260101-000000-1-000003.json").write_text("{")
    (folder / "notes.json").write_text("{}")
    feed = Feed(catalog, SavedRuns(folder))
    feed.read_saved()
    assert [r.id[-1] for r in catalog.runs()] == ["1"]


@pytest.mark.parametrize(
    "bad", ["../secret", "..%2fsecret", "/etc/passwd", "notes", "", "20260101-000000-1-000001/../x"]
)
def test_an_id_from_a_url_cannot_name_a_file_that_is_not_a_run(tmp_path, bad):
    folder = tmp_path / "logs"
    _save(folder, "20260101-000000-1-000001")
    (tmp_path / "secret.json").write_text('{"found": true}')
    (folder / "notes.json").write_text('{"found": true}')
    assert SavedRuns(folder).document("20260101-000000-1-000001")
    assert SavedRuns(folder).document(bad) is None


def test_the_ids_the_engine_mints_are_ones_the_dashboard_reads(tmp_path):
    from batcher.api.terminal import event_log
    from batcher.observe.catalog import saved

    minted = event_log._query_id(7)
    assert saved._ID.fullmatch(minted), minted
    assert re.fullmatch(r"[\w-]+", minted)


# --- size --------------------------------------------------------------------------------------


def test_a_page_of_thousands_of_pipelines_stays_a_page(catalog):
    """What must not grow with the catalog is what is sent. No timing is asserted here."""
    catalog.add(
        _run(i, f"p{i % 5000}", "failed" if i % 97 == 0 else "done", sources=(f"t{i % 5000}",))
        for i in range(10_000)
    )
    page = pipelines_page(catalog, Ask(limit=100))
    assert (page["total"], page["matched"], len(page["rows"])) == (5000, 5000, 100)
    assert _ids(pipelines_page(catalog, Ask(text="source:t4321"))) == ["p4321"]
    assert len(json.dumps(home(catalog))) < 100_000
    assert len(json.dumps(search(catalog, "read"))) < 100_000


def test_the_front_page_strip_counts_each_of_the_days_runs_once(catalog):
    assert home(catalog)["activity"] is None
    now = time.time()
    ages = [90_000, 7200, 7100, 30, 0]  # the first is more than a day old
    runs = [_run(i, status="failed" if i == 1 else "done") for i in range(len(ages))]
    for run, age in zip(runs, ages, strict=True):
        run.started = now - age
    catalog.add(runs)
    strip = home(catalog)["activity"]
    assert sum(b[1] for b in strip["bars"]) == 4
    assert sum(b[2] for b in strip["bars"]) == 1
    assert strip["bars"][0][0] == pytest.approx(now - 7200, abs=1)
    assert strip["bars"][0][1:] == [2, 1]  # each bar spans 150 seconds here
