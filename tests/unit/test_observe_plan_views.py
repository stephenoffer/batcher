"""The dashboard's plan renderings: the EXPLAIN tree, the optimizer diff, and live telemetry.

These cover the three things the UI now shows that nothing measured before: the plan as
text, what the optimizer changed between the plan you wrote and the plan that ran, and the
distributed/accelerator events the activity store used to drop on the floor.

Every assertion here is about *not inventing*: an unmeasured operator prints no timing, a
missing logical plan reports "not recorded" rather than "no changes", and a single-node run
carries no accelerator panel.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request

import pytest

from batcher._internal import events
from batcher.observe.dag import build_dag, explain_rows, explain_text, plan_diff
from batcher.observe.server import UIServer
from batcher.observe.store import ActivityStore

# --- fixtures ---------------------------------------------------------------


def _scan(source_id: int = 0) -> dict:
    return {"op": "scan", "source_id": source_id}


def _predicate() -> dict:
    return {
        "e": "binary",
        "op": "gt",
        "left": {"e": "col", "name": "amount"},
        "right": {"e": "lit", "value": 100},
    }


@pytest.fixture
def logical() -> dict:
    """A filter sitting above a join — the shape every pushdown rule exists to fix."""
    return {
        "op": "filter",
        "predicate": _predicate(),
        "input": {
            "op": "hash_join",
            "join_type": "inner",
            "left_keys": ["id"],
            "left": _scan(0),
            "right": _scan(1),
        },
    }


@pytest.fixture
def optimized() -> dict:
    """The same query with the filter pushed onto the left scan."""
    return {
        "op": "hash_join",
        "join_type": "inner",
        "left_keys": ["id"],
        "left": {"op": "filter", "predicate": _predicate(), "input": _scan(0)},
        "right": _scan(1),
    }


# --- EXPLAIN ----------------------------------------------------------------


def test_explain_renders_the_tree_in_plan_order(optimized):
    rows = explain_rows(optimized)
    assert [r["kind"] for r in rows] == ["hash_join", "filter", "scan", "scan"]
    # op_id is the pre-order index, the same identity the graph and the metrics use.
    assert [r["op_id"] for r in rows] == [0, 1, 2, 3]


def test_explain_op_ids_match_the_graphs(optimized):
    graph = build_dag(optimized, [])
    by_id = {n["op_id"]: (n["kind"], n["detail"]) for n in graph["nodes"]}
    for row in explain_rows(optimized):
        assert by_id[row["op_id"]] == (row["kind"], row["detail"])


def test_explain_of_an_unmeasured_plan_prints_no_timing(optimized):
    text = explain_text(optimized)
    assert "hash_join" in text and "amount > 100" in text
    assert "ms" not in text


def test_explain_prints_a_measurement_only_where_one_exists(optimized):
    ops = [{"op_id": 0, "measured": True, "elapsed_ms": 4.25, "rows_out": 900}]
    text = explain_text(optimized, ops)
    lines = text.splitlines()
    assert "4.25 ms" in lines[1] and "900 rows" in lines[1]
    # The unmeasured operators below it get no invented zero.
    assert sum("ms" in line for line in lines) == 1


def test_explain_closes_the_spine_under_the_last_child(optimized):
    text = explain_text(optimized)
    # The right-hand scan is the last child of the join, so nothing continues below it.
    assert text.splitlines()[-1].lstrip().startswith("└─")


def test_explain_has_an_ascii_form_for_a_terminal_that_cannot_encode_box_drawing(optimized):
    text = explain_text(optimized, ascii_only=True)
    assert text.isascii()


def test_explain_of_no_plan_is_empty_not_an_error():
    assert explain_rows(None) == []
    assert explain_text(None) == ""


# --- optimizer diff ---------------------------------------------------------


def test_plan_diff_reports_a_pushdown_as_one_primary_change(logical, optimized):
    diff = plan_diff(logical, optimized)
    primary = [c for c in diff["changes"] if c["primary"]]
    assert len(primary) == 1
    assert primary[0]["kind"] == "filter"
    assert primary[0]["change"] == "moved"
    assert "before hash_join" in primary[0]["note"]


def test_plan_diff_keeps_the_knock_on_moves_but_does_not_promote_them(logical, optimized):
    diff = plan_diff(logical, optimized)
    # Every operator the filter passed did move; they are reported, just not as the finding.
    assert len(diff["changes"]) > 1
    assert all(not c["primary"] for c in diff["changes"][1:])


def test_plan_diff_notices_a_removed_operator(logical):
    optimized = logical["input"]  # the filter was proved unnecessary
    diff = plan_diff(logical, optimized)
    removed = [c for c in diff["changes"] if c["change"] == "removed"]
    assert [c["kind"] for c in removed] == ["filter"]
    assert diff["before_ops"] == 4 and diff["after_ops"] == 3


def test_plan_diff_notices_an_added_operator(logical):
    optimized = {"op": "project", "items": ["a"], "input": logical}
    diff = plan_diff(logical, optimized)
    assert [c["kind"] for c in diff["changes"] if c["change"] == "added"] == ["project"]


def test_plan_diff_of_an_untouched_plan_says_so(optimized):
    diff = plan_diff(optimized, optimized)
    assert diff["identical"] is True
    assert diff["changes"] == []
    assert "as written" in diff["summary"]


def test_plan_diff_distinguishes_not_recorded_from_no_changes(optimized):
    missing = plan_diff(None, optimized)
    assert missing["available"] is False
    # The dangerous conflation: "we have nothing to compare" must never read as "nothing
    # changed", which would credit the optimizer with leaving a plan alone it never saw.
    assert missing["identical"] is False


def test_plan_diff_counts_every_operator_kind_on_both_sides(logical, optimized):
    counts = {c["kind"]: c for c in plan_diff(logical, optimized)["counts"]}
    assert counts["scan"]["before"] == counts["scan"]["after"] == 2
    assert counts["filter"]["delta"] == 0


# --- pipeline stages --------------------------------------------------------


def test_stages_group_the_operators_that_stream_together(optimized):
    graph = build_dag(optimized, [])
    by_kind = {}
    for node in graph["nodes"]:
        by_kind.setdefault(node["kind"], []).append(node["stage"])
    # The scans and the filter stream into the join build; the join is a breaker above them.
    assert by_kind["scan"] == [0, 0]
    assert by_kind["filter"] == [0]
    assert by_kind["hash_join"] == [1]
    assert graph["stages"] == 2


# --- live telemetry ---------------------------------------------------------


def _emit(store: ActivityStore, kind: str, query_id: str, name: str = "", **fields) -> None:
    store.handle(events.Event(kind, time.monotonic(), time.time(), query_id, name, fields))


@pytest.fixture
def store_with_a_gpu_job() -> ActivityStore:
    store = ActivityStore()
    _emit(store, events.QUERY_START, "q1", "embed", label="embed", signature="sig")
    _emit(store, events.PARTITION, "q1", "map", op_id=1, total=8, rows=1000)
    _emit(store, events.PARTITION, "q1", "map", op_id=1, total=8, rows=1000)
    _emit(
        store,
        events.GPU,
        "q1",
        device="gpu0",
        util_pct=91.0,
        mem_used_bytes=12 << 30,
        mem_total_bytes=16 << 30,
    )
    _emit(store, events.INFER, "q1", "map", rows=1000, latency_ms=40.0, blocked_ms=2.0)
    _emit(store, events.SKIPPED, "q1", count=3, reason="decode error")
    _emit(store, events.POOL, "q1", "map", size=4, pending=2)
    _emit(
        store,
        events.QUERY_END,
        "q1",
        ok=True,
        total_ms=500.0,
        rows=2000,
        profile={"ops": [], "optimized_ir": _scan(), "logical_ir": _scan()},
    )
    return store


def test_the_store_no_longer_drops_distributed_and_accelerator_events(store_with_a_gpu_job):
    live = store_with_a_gpu_job.query("q1")["live"]
    assert live["partitions"]["done"] == 2
    assert live["partitions"]["total"] == 8
    assert live["gpu"]["gpu0"]["util_pct"] == 91.0
    assert live["inference"]["batches"] == 1
    assert live["skipped"]["total"] == 3
    assert live["pool"] == {"size": 4, "pending": 2}


def test_dropped_rows_are_surfaced_rather_than_lost(store_with_a_gpu_job):
    live = store_with_a_gpu_job.live("q1")
    assert live["skipped"]["by_reason"] == {"decode error": 3}


def test_an_ordinary_single_node_run_carries_no_accelerator_panel():
    store = ActivityStore()
    _emit(store, events.QUERY_START, "q2", "plain", label="plain")
    _emit(store, events.QUERY_END, "q2", ok=True, total_ms=1.0, rows=1)
    assert store.query("q2")["live"] is None


def test_live_defaults_to_the_most_recently_active_job(store_with_a_gpu_job):
    assert store_with_a_gpu_job.live()["query_id"] == "q1"


def test_live_of_a_process_that_never_distributed_is_none():
    assert ActivityStore().live() is None


# --- HTTP -------------------------------------------------------------------


@pytest.fixture
def ui():
    """A UI server, with metrics collection detached again on the way out.

    Serving `/metrics` or `/api/metrics` calls `start_metrics()` for you -- deliberately, so a
    first scrape does not come back empty -- which subscribes the collector to the event bus.
    That is right in a process someone is scraping and wrong to leave behind in a test:
    `events.listening()` is global state the engine reads to decide whether optional work is
    worth doing, so a test that fetches a metrics route switches that work on for every test
    after it in the same process, and makes any later assertion about an *unobserved* engine
    unable to fail. `test_device_link_and_gds.py::test_nothing_is_probed_when_nobody_is_listening`
    is the assertion that catches it.
    """
    from batcher.observe import reset_metrics, stop_metrics

    server = UIServer(ActivityStore(), port=0)
    server.start()
    try:
        yield server
    finally:
        server.stop()
        reset_metrics()
        stop_metrics()


def _fetch(server: UIServer, path: str, **kwargs) -> tuple[int, dict, bytes]:
    request = urllib.request.Request(server.url + path, **kwargs)
    with urllib.request.urlopen(request) as response:
        return response.status, dict(response.headers), response.read()


def test_the_api_publishes_its_own_route_index(ui):
    _status, _headers, body = _fetch(ui, "/api")
    paths = {r["path"] for r in json.loads(body)["routes"]}
    assert {"/api/summary", "/api/live", "/api/metrics"} <= paths
    # Every advertised route must actually answer, or the index is a list of promises.
    for path in paths:
        assert _fetch(ui, path)[0] == 200


def test_metrics_are_served_in_both_json_and_prometheus_form(ui):
    _status, headers, body = _fetch(ui, "/metrics")
    assert headers["Content-Type"].startswith("text/plain")
    assert b"batcher_queries_total" in body
    assert "total" in json.loads(_fetch(ui, "/api/metrics")[2])["queries"]


def test_assets_revalidate_instead_of_re_downloading(ui):
    _status, headers, body = _fetch(ui, "/js/app.js")
    etag = headers["ETag"]
    with pytest.raises(urllib.error.HTTPError) as caught:
        _fetch(ui, "/js/app.js", headers={"If-None-Match": etag})
    assert caught.value.code == 304
    assert len(body) > 0


def test_a_json_payload_is_compressed_when_the_browser_accepts_it(ui):
    _status, headers, body = _fetch(ui, "/app.css", headers={"Accept-Encoding": "gzip"})
    assert headers["Content-Encoding"] == "gzip"
    assert b"--blue" in gzip.decompress(body)


def test_head_answers_without_a_body(ui):
    status, headers, body = _fetch(ui, "/api/summary", method="HEAD")
    assert status == 200
    assert body == b""
    assert int(headers["Content-Length"]) > 0


def test_the_api_refuses_every_mutating_verb_except_the_one_write(ui):
    # A read route rejects every mutation. The dashboard's one write is `/api/pipeline/meta`,
    # tested on its own below — everything else stays read-only.
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        with pytest.raises(urllib.error.HTTPError) as caught:
            _fetch(ui, "/api/summary", method=method, data=b"")
        assert caught.value.code == 405
        assert caught.value.headers["Allow"] == "GET, HEAD, POST"
    # Even the write route accepts only POST, not the other mutating verbs.
    for method in ("PUT", "DELETE", "PATCH"):
        with pytest.raises(urllib.error.HTTPError) as caught:
            _fetch(ui, "/api/pipeline/meta", method=method, data=b"{}")
        assert caught.value.code == 405


def test_every_response_forbids_content_sniffing_and_framing(ui):
    _status, headers, _body = _fetch(ui, "/")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    # The dashboard renders query labels and log lines; a `self`-only script policy is what
    # keeps a stray escaping bug from becoming code execution in the operator's browser.
    assert "script-src 'self'" in headers["Content-Security-Policy"]


# --- pipeline identity: name, id, thumbnail, and the registry -----------------

from batcher.observe.pipelines import PipelineRegistry  # noqa: E402


def _agg_ir() -> dict:
    return {
        "op": "aggregate",
        "group_keys": [{"alias": "region"}],
        "aggregates": [{"func": "sum"}],
        "input": {"op": "filter", "predicate": _predicate(), "input": _scan(0)},
    }


@pytest.fixture
def registered_store(tmp_path):
    """A store whose pipeline registry writes to a tmp file, with one pipeline run twice.

    Two distinct query ids under one signature, so the group genuinely has two runs — the
    same shape a real pipeline has.
    """
    store = ActivityStore(registry=PipelineRegistry(path=tmp_path / "pipelines.json"))
    for i in range(2):
        qid = f"run-{i}"
        _emit(store, events.QUERY_START, qid, "aggregate", label="aggregate", signature="sig-1")
        _emit(
            store,
            events.QUERY_END,
            qid,
            ok=True,
            total_ms=10.0 + i,
            rows=3,
            profile={"ops": [], "optimized_ir": _agg_ir()},
        )
    assert store.pipelines()[0]["runs"] == 2
    return store


def test_a_pipeline_carries_a_stable_id_and_a_plan_shape(registered_store):
    p = registered_store.pipelines()[0]
    # The id is the plan signature — the same identity Kyber keys learned stats on.
    assert p["pipeline_id"] == "sig-1"
    assert p["signature"] == "sig-1"
    # The plan shape is the thumbnail's fingerprint: the operators, laid out, no measurements.
    kinds = [n["kind"] for n in p["plan_shape"]["nodes"]]
    assert kinds == ["aggregate", "filter", "scan"]
    assert all("elapsed_ms" not in n for n in p["plan_shape"]["nodes"])
    assert p["plan_shape"]["edges"]


def test_an_unnamed_pipeline_reports_an_empty_name_not_a_guess(registered_store):
    # The backend does not invent a name — that is the frontend's job from the shape. It
    # reports "" so the two cannot disagree about what the default is.
    assert registered_store.pipelines()[0]["name"] == ""


def test_naming_a_pipeline_persists_across_a_reload(tmp_path):
    path = tmp_path / "pipelines.json"
    store = ActivityStore(registry=PipelineRegistry(path=path))
    _emit(store, events.QUERY_START, "p0", "aggregate", label="aggregate", signature="sig-1")
    _emit(
        store,
        events.QUERY_END,
        "p0",
        ok=True,
        total_ms=5.0,
        rows=1,
        profile={"ops": [], "optimized_ir": _agg_ir()},
    )
    store.pipelines()  # stamps first-seen
    store.set_pipeline_meta("sig-1", name="Nightly rollup", note="watch the spill")

    # A fresh registry reading the same file sees the name — the whole point of "for later".
    reloaded = PipelineRegistry(path=path)
    meta = reloaded.get("sig-1")
    assert meta.name == "Nightly rollup"
    assert meta.note == "watch the spill"
    assert meta.first_seen_wall > 0


def test_the_name_shows_up_in_the_pipeline_listing(registered_store):
    registered_store.set_pipeline_meta("sig-1", name="My rollup")
    assert registered_store.pipelines()[0]["name"] == "My rollup"


def test_setting_a_note_leaves_the_name_intact_and_vice_versa(tmp_path):
    reg = PipelineRegistry(path=tmp_path / "pipelines.json")
    reg.set_meta("sig-1", name="Keep me")
    reg.set_meta("sig-1", note="just a note")
    assert reg.get("sig-1").name == "Keep me"
    assert reg.get("sig-1").note == "just a note"


def test_a_corrupt_registry_file_starts_empty_rather_than_crashing(tmp_path):
    path = tmp_path / "pipelines.json"
    path.write_text("{ this is not json")
    reg = PipelineRegistry(path=path)  # must not raise
    assert reg.all() == {}
    # And a subsequent write repairs it.
    reg.set_meta("sig-1", name="ok")
    assert PipelineRegistry(path=path).get("sig-1").name == "ok"


def test_names_and_notes_are_clamped_to_a_sane_length(tmp_path):
    reg = PipelineRegistry(path=tmp_path / "pipelines.json")
    meta = reg.set_meta("sig-1", name="x" * 5000, note="y" * 5000)
    assert len(meta.name) <= 200
    assert len(meta.note) <= 2000


def test_the_meta_write_endpoint_names_a_pipeline_over_http(tmp_path):
    store = ActivityStore(registry=PipelineRegistry(path=tmp_path / "pipelines.json"))
    _emit(store, events.QUERY_START, "p0", "agg", label="agg", signature="sig-1")
    _emit(
        store,
        events.QUERY_END,
        "p0",
        ok=True,
        total_ms=5.0,
        rows=1,
        profile={"ops": [], "optimized_ir": _scan()},
    )
    server = UIServer(store, port=0)
    server.start()
    try:
        request = urllib.request.Request(
            server.url + "/api/pipeline/meta",
            data=json.dumps({"pipeline_id": "sig-1", "name": "Renamed"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 200
            assert json.loads(response.read())["name"] == "Renamed"
        listed = json.loads(_fetch_url(server, "/api/pipelines"))
        assert listed["pipelines"][0]["name"] == "Renamed"
    finally:
        server.stop()


def test_the_meta_endpoint_rejects_a_body_with_no_pipeline_id(tmp_path):
    store = ActivityStore(registry=PipelineRegistry(path=tmp_path / "pipelines.json"))
    server = UIServer(store, port=0)
    server.start()
    try:
        request = urllib.request.Request(
            server.url + "/api/pipeline/meta",
            data=json.dumps({"name": "no id here"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        assert caught.value.code == 400
    finally:
        server.stop()


def _fetch_url(server, path):
    with urllib.request.urlopen(server.url + path) as response:
        return response.read()
