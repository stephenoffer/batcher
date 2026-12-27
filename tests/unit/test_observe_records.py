"""What a real query leaves for the dashboard, end to end: run it, then ask the API for it.

These run the engine, because the contract is between two halves that never import each other:
the terminal path writes a document, and the dashboard finds it by what is in it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

import batcher as bt
from batcher.api.terminal.event_log import flush_event_log
from batcher.config import option_context
from batcher.observe.pipelines import PipelineRegistry
from batcher.observe.server import UIServer
from batcher.observe.store import ActivityStore

pytestmark = pytest.mark.unit


@pytest.fixture
def logs(tmp_path):
    folder = tmp_path / "logs"
    with option_context(
        "observability.event_log", True, "observability.event_log_dir", str(folder)
    ):
        yield folder


def _store(tmp_path, folder=None):
    registry = PipelineRegistry(tmp_path / "pipelines.json")
    return ActivityStore(registry=registry, history=folder)


def _documents(folder):
    assert flush_event_log(10)
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def _sales():
    return bt.from_pydict({"region": ["a", "b", "a"], "amount": [1, 2, 3]})


def _boom(batch):
    raise ValueError("no such region: 'x'")


# --- what a run leaves behind --------------------------------------------------------------------


def test_a_finished_run_records_what_somebody_would_search_for(logs):
    with option_context("observability.query_label", "nightly"):
        _sales().group_by("region").agg(total=bt.col("amount").sum()).collect()
    (document,) = _documents(logs)
    assert document["query_label"] == "nightly"
    assert [c["name"] for c in document["columns"]] == ["region", "total"]
    assert document["signature"]
    assert document["started_wall"] > 1e9


def test_a_failed_run_is_recorded_with_its_error_and_where_it_was_raised(logs):
    with pytest.raises(ValueError, match="no such region"):
        _sales().map_batches(_boom).collect()
    (document,) = _documents(logs)
    assert "no such region" in document["error"]
    assert document["functions"] == ["_boom"]
    assert document["raised_at"][-1].endswith("in _boom")
    assert not any("raise ValueError" in line for line in document["raised_at"])


def test_a_failure_does_not_enter_the_history_of_measured_runs(logs):
    with pytest.raises(ValueError, match="no such region"):
        _sales().map_batches(_boom).collect()
    _sales().collect()
    assert len(_documents(logs)) == 2
    assert all(not getattr(run, "error", "") for run in bt.query_history())
    assert len(bt.query_history()) == 1


def test_a_reporting_error_never_replaces_the_result(logs, monkeypatch):
    from batcher.api.terminal.reports import facts

    called = []

    def broken(plan):
        called.append(plan)
        raise RuntimeError("cannot describe")

    monkeypatch.setattr(facts, "_function_names", broken)
    assert _sales().collect().to_pydict()["amount"] == [1, 2, 3]
    assert called


def test_a_failure_that_cannot_be_recorded_still_raises_the_original_error(logs, monkeypatch):
    from batcher.api.terminal.reports import facts

    called = []

    def unencodable(sources):
        called.append(sources)
        return {("not", "a", "json", "key"): 1}

    monkeypatch.setattr(facts, "source_names", unencodable)
    with pytest.raises(ValueError, match="no such region"):
        _sales().map_batches(_boom).collect()
    assert called


# --- a run in the process that serves the dashboard ----------------------------------------------


def test_rows_are_kept_only_when_asked_for_and_never_written_to_disk(tmp_path, logs):
    store = _store(tmp_path)
    detach = store.attach()
    try:
        _sales().collect()
        with option_context("observability.ui_result_rows", 2):
            _sales().collect()
    finally:
        detach()
    kept = [store.query(r.id)["preview"] for r in reversed(store.catalog.runs())]
    assert kept == [None, [["a", "1"], ["b", "2"]]]
    documents = _documents(logs)
    assert len(documents) == 2
    assert not any("preview" in d for d in documents)


def test_a_value_the_preview_cannot_show_does_not_fail_the_query():
    from batcher.api.terminal.reports.facts import result_preview

    class Unshowable:
        def slice(self, *_):
            raise OverflowError("date value out of range")

    assert result_preview(Unshowable(), 5) is None


def test_the_system_page_reports_the_settings_the_queries_ran_with(tmp_path):
    from batcher.observe.system import system_snapshot

    store = _store(tmp_path)
    detach = store.attach()
    try:
        with option_context("observability.ui_result_rows", 7):
            _sales().collect()
    finally:
        detach()
    assert system_snapshot(store.config)["config"]["ui_result_rows"] == 7


def test_the_log_says_which_level_is_being_recorded(tmp_path):
    """An empty log means two different things, and only this tells them apart."""
    import logging

    logger = logging.getLogger("batcher")
    before, store = logger.level, _store(tmp_path)
    try:
        for level in ("WARNING", "INFO"):
            logger.setLevel(level)
            assert store.find_logs()["recording"] == level
    finally:
        logger.setLevel(before)


# --- a run another process left ------------------------------------------------------------------


def test_a_dashboard_started_later_shows_earlier_runs_in_full(tmp_path, logs):
    _sales().filter(bt.col("amount") > 1).collect()
    assert len(_documents(logs)) == 1
    store = _store(tmp_path, logs)
    store._feed.read_saved()
    (run,) = store.catalog.runs()
    assert run.saved
    detail = store.query(run.id)
    assert detail["summary"]["pipeline"] == run.pipeline
    assert detail["profile"]["ops"]


def test_the_same_plan_is_one_pipeline_across_processes(tmp_path, logs):
    query = _sales().sort("amount")
    query.collect()
    assert len(_documents(logs)) == 1
    store = _store(tmp_path, logs)
    store._feed.read_saved()
    detach = store.attach()
    try:
        query.collect()
    finally:
        detach()
    assert [p.runs for p in store.catalog.pipelines()] == [2]


# --- over HTTP -----------------------------------------------------------------------------------


@pytest.fixture
def ui(tmp_path):
    store = _store(tmp_path)
    detach = store.attach()
    server = UIServer(store, port=0)
    server.start()
    yield server.url, store
    server.stop()
    detach()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read())


def _post(url, body):
    request = urllib.request.Request(
        f"{url}/api/pipeline/meta",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def test_every_page_of_the_dashboard_gets_an_answer(ui):
    url, store = ui
    _sales().collect()
    key = store.catalog.pipelines()[0].id
    assert _get(f"{url}/api/home")["runs"] == 1
    assert _get(f"{url}/api/catalog?q=runs:1")["matched"] == 1
    assert _get(f"{url}/api/runs?pipeline={key}")["matched"] == 1
    # A busy test machine can add a note of its own, so this only rules out a false failure.
    assert "failed" not in [r["rule"] for r in _get(f"{url}/api/warnings")["rules"]]
    assert _get(f"{url}/api/fields")
    assert _get(f"{url}/api/search?q={key[:8]}")["pipelines"][0]["id"] == key
    assert _get(f"{url}/api/pipeline?signature={key}")["pipeline"]["id"] == key
    assert "lines" in _get(f"{url}/api/logs/search?q=x")


def test_a_link_with_nonsense_in_it_shows_the_default_page(ui):
    url, _ = ui
    _sales().collect()
    page = _get(f"{url}/api/runs?offset=x&limit=nan&since=inf&sort=__class__&q=duration:x")
    assert page["matched"] == 1
    assert len(page["errors"]) == 1


def test_tags_a_star_and_mutes_are_saved_and_searchable(ui):
    url, store = ui
    _sales().collect()
    key = store.catalog.pipelines()[0].id
    _post(url, {"pipeline_id": key, "tags": ["finance"], "starred": True, "muted": ["spill"]})
    _post(url, {"pipeline_id": key, "name": "Sales"})
    (row,) = _get(f"{url}/api/catalog?q=tag:finance%20starred:yes")["rows"]
    assert (row["name"], row["tags"], row["muted"]) == ("Sales", ["finance"], ["spill"])


@pytest.mark.parametrize("body", [{"tags": "finance"}, {"muted": {"a": 1}}, {"starred": "yes"}])
def test_a_malformed_setting_is_refused(ui, body):
    url, _ = ui
    with pytest.raises(urllib.error.HTTPError) as caught:
        _post(url, {"pipeline_id": "p", **body})
    assert caught.value.code == 400


def test_two_dashboards_do_not_overwrite_each_others_notes(tmp_path):
    path = tmp_path / "pipelines.json"
    first, second = PipelineRegistry(path), PipelineRegistry(path)
    first.set_meta("a", name="A")
    second.set_meta("a", note="from the other one")
    second.set_meta("b", starred=True)
    first.set_meta("a", tags=["x"])
    saved = PipelineRegistry(path).all()
    assert (saved["a"].name, saved["a"].note, saved["a"].tags) == (
        "A",
        "from the other one",
        ("x",),
    )
    assert saved["b"].starred
