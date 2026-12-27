"""The event bus, the activity store, the terminal reporter, and the web dashboard.

Covers the contract each piece promises rather than its implementation: the bus is free
and non-propagating, the store is bounded and cursor-correct, the reporter refuses to
render into a non-terminal, and the UI serves what the store holds.
"""

from __future__ import annotations

import io
import json
import logging
import urllib.error
import urllib.request

import pytest

from batcher._internal import events
from batcher._internal import logging as blog
from batcher.observe.console import ConsoleReporter, should_render
from batcher.observe.server import UIServer
from batcher.observe.store import ActivityStore
from batcher.observe.theme import detect

pytestmark = pytest.mark.unit


@pytest.fixture
def bus():
    """Isolate each test from any sink another test (or the conductor) left attached."""
    saved = events._subscribers
    events._subscribers = ()
    yield events
    events._subscribers = saved


# --- the bus ----------------------------------------------------------------


def test_publish_is_a_noop_with_no_subscribers(bus):
    assert bus.listening() is False
    bus.publish(bus.QUERY_START, query_id="q1")  # must not raise


def test_subscribe_delivers_and_unsubscribe_stops_delivery(bus):
    seen: list[events.Event] = []
    off = bus.subscribe(seen.append)
    bus.publish(bus.QUERY_START, query_id="q1", name="scan", label="scan")
    assert [e.kind for e in seen] == [bus.QUERY_START]
    assert seen[0].fields["label"] == "scan"
    off()
    bus.publish(bus.QUERY_END, query_id="q1")
    assert len(seen) == 1


def test_unsubscribe_is_idempotent(bus):
    off = bus.subscribe(lambda _e: None)
    off()
    off()  # a second detach must not raise
    assert bus.listening() is False


def test_a_raising_sink_never_propagates_to_the_publisher(bus):
    """Observability must not be able to fail the query it is observing."""
    delivered: list[str] = []

    def boom(_event):
        raise RuntimeError("sink is broken")

    bus.subscribe(boom)
    bus.subscribe(lambda e: delivered.append(e.kind))
    bus.publish(bus.QUERY_END, query_id="q1")  # must not raise
    # The healthy sink still received the event despite the broken one.
    assert delivered == [bus.QUERY_END]


# --- structured logging -----------------------------------------------------


def test_log_kv_renders_fields_in_human_format(tmp_path):
    log_file = tmp_path / "kv.log"
    blog._applied = None
    blog.configure(_obs(log_file, "human"))
    blog.log_kv(blog.get_logger("kyber"), logging.INFO, "join reorder", tables=3)
    _flush()
    assert "join reorder  tables=3" in log_file.read_text()


def test_log_kv_nests_fields_in_json_format(tmp_path):
    log_file = tmp_path / "kv.json"
    blog._applied = None
    blog.configure(_obs(log_file, "json"))
    blog.log_kv(blog.get_logger("carbonite"), logging.INFO, "spilled", bytes=2048)
    _flush()
    record = json.loads(log_file.read_text().splitlines()[0])
    assert record["message"] == "spilled"
    assert record["fields"] == {"bytes": 2048}


def test_log_records_are_mirrored_onto_the_bus(bus, tmp_path):
    blog._applied = None
    blog.configure(_obs(tmp_path / "bus.log", "human"))
    seen: list[events.Event] = []
    bus.subscribe(seen.append)
    blog.log_kv(blog.get_logger("kyber"), logging.WARNING, "pushdown blocked", op="join")
    assert [e.kind for e in seen] == [bus.LOG]
    assert seen[0].fields["message"] == "pushdown blocked"
    assert seen[0].fields["fields"] == {"op": "join"}


def _obs(log_file, fmt):
    from batcher.config import ObservabilityConfig

    return ObservabilityConfig(
        log_level="INFO", console=False, log_file=str(log_file), log_format=fmt
    )


def _flush():
    for handler in blog.get_logger().handlers:
        handler.flush()


# --- the store --------------------------------------------------------------


def _feed(store, kind, **kwargs):
    store.handle(events.Event(kind=kind, ts=1.0, wall=1.0, **kwargs))


def test_store_folds_a_query_lifecycle(bus):
    store = ActivityStore()
    _feed(store, events.QUERY_START, query_id="q1", name="aggregate", fields={"label": "aggregate"})
    _feed(store, events.STAGE_START, query_id="q1", name="scan", fields={"op_id": 1})
    _feed(
        store,
        events.STAGE_END,
        query_id="q1",
        name="scan",
        fields={"op_id": 1, "rows_out": 500, "elapsed_ms": 12.5, "spilled": True},
    )
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": True, "total_ms": 30.0, "rows": 3})

    [summary] = store.queries()
    assert (summary["label"], summary["status"], summary["rows"]) == ("aggregate", "ok", 3)
    detail = store.query("q1")
    assert detail["stages"] == [
        {
            "op_id": 1,
            "kind": "scan",
            "est_rows": None,
            "rows_out": 500,
            "elapsed_ms": 12.5,
            # The CPU the operator consumed and the magnitude behind `spilled`, which
            # cannot tell a 1 GB spill from a 100 GB one. Both `0` here because this
            # synthetic event carries neither — and `0` means unmeasured, which is exactly
            # what the streaming executor reports for them on a real run.
            "cpu_ms": 0.0,
            "spilled": True,
            "spill_bytes": 0,
            "done": True,
        }
    ]


def test_store_marks_a_failed_query(bus):
    store = ActivityStore()
    _feed(store, events.QUERY_START, query_id="q1", fields={"label": "join"})
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": False, "error": "PlanError: bad"})
    assert store.queries()[0]["status"] == "error"
    assert store.summary()["n_failed"] == 1


def test_store_evicts_oldest_queries_and_does_not_leak_the_index(bus):
    """The ring buffer bounds memory — including the id index, which is easy to leak."""
    store = ActivityStore(max_queries=2)
    for i in range(5):
        _feed(store, events.QUERY_START, query_id=f"q{i}", fields={"label": f"q{i}"})
    assert len(store.queries()) == 2
    assert len(store._by_id) == 2
    assert store.query("q0") is None  # aged out
    assert store.query("q4") is not None


def test_store_ignores_events_for_an_unknown_query(bus):
    store = ActivityStore()
    _feed(store, events.STAGE_END, query_id="ghost", fields={"op_id": 1})
    assert store.queries() == []


def test_log_cursor_advances_and_survives_eviction(bus):
    store = ActivityStore(max_logs=3)
    for i in range(5):
        _feed(store, events.LOG, name="kyber", fields={"level": "INFO", "message": f"m{i}"})
    first = store.logs(since=0)
    # Only the last three survive; the cursor reports the true end of the stream, so a
    # poller resuming from it gets nothing rather than replaying.
    assert [line["message"] for line in first["lines"]] == ["m2", "m3", "m4"]
    assert first["cursor"] == 5
    assert store.logs(since=first["cursor"])["lines"] == []


# --- the console reporter ---------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "isatty", "expected"),
    [("off", True, False), ("on", False, True), ("auto", True, True), ("auto", False, False)],
)
def test_should_render_respects_mode_and_tty(mode, isatty, expected, monkeypatch):
    # Every variable `"auto"` consults besides the stream, or the answer is the runner's.
    for name in ("NO_COLOR", "TERM", "CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    stream = io.StringIO()
    stream.isatty = lambda: isatty
    assert should_render(mode, stream) is expected


def test_auto_declines_to_render_when_no_color_is_set(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    stream = io.StringIO()
    stream.isatty = lambda: True
    assert should_render("auto", stream) is False


def test_reporter_prints_a_summary_line_on_query_end(bus):
    stream = io.StringIO()
    reporter = ConsoleReporter(stream=stream, live=False)
    reporter.handle(events.Event(events.QUERY_START, 1.0, 1.0, "q1", "", {"label": "aggregate"}))
    reporter.handle(
        events.Event(
            events.QUERY_END, 2.0, 2.0, "q1", "", {"ok": True, "total_ms": 42.0, "rows": 7}
        )
    )
    out = stream.getvalue()
    assert "aggregate" in out and "7 rows" in out and "42ms" in out
    # A non-live reporter must emit no escape codes — they would corrupt a log file.
    assert "\x1b" not in out


def test_reporter_marks_a_failed_query(bus):
    stream = io.StringIO()
    reporter = ConsoleReporter(stream=stream, live=False)
    reporter.handle(events.Event(events.QUERY_START, 1.0, 1.0, "q1", "", {"label": "join"}))
    reporter.handle(
        events.Event(events.QUERY_END, 2.0, 2.0, "q1", "", {"ok": False, "error": "PlanError: bad"})
    )
    assert "PlanError: bad" in stream.getvalue()


def test_reporter_survives_a_closed_stream(bus):
    """A reporter can outlive its stream; that must not surface as a query failure."""
    stream = io.StringIO()
    reporter = ConsoleReporter(stream=stream, live=False)
    stream.close()
    reporter.handle(events.Event(events.QUERY_END, 1.0, 1.0, "q1", "", {"ok": True}))  # no raise


# --- the web dashboard ------------------------------------------------------


@pytest.fixture
def ui(bus):
    """A dashboard on an OS-chosen port, torn down after the test."""
    store = ActivityStore()
    server = UIServer(store, port=0)
    url = server.start()
    yield url, store
    server.stop()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read())


def test_ui_serves_the_app_shell_and_assets(ui):
    url, _ = ui
    for path, needle in (
        ("/", b"Batcher"),
        ("/js/app.js", b"import"),
        ("/js/plan/graph.js", b"PlanGraph"),
        ("/app.css", b"--bg"),
    ):
        with urllib.request.urlopen(f"{url}{path}", timeout=5) as response:
            assert response.status == 200
            assert needle in response.read()


def test_ui_reports_queries_the_store_received(ui):
    url, store = ui
    _feed(store, events.QUERY_START, query_id="q1", fields={"label": "scan"})
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": True, "total_ms": 5.0, "rows": 9})
    assert _get(f"{url}/api/queries")["queries"][0]["label"] == "scan"
    assert _get(f"{url}/api/summary")["total_rows"] == 9
    assert _get(f"{url}/api/query/q1")["rows"] == 9


def test_ui_404s_an_unknown_query_and_route(ui):
    url, _ = ui
    for path in ("/api/query/nope", "/api/nonsense"):
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _get(f"{url}{path}")
        assert excinfo.value.code == 404


def test_ui_refuses_a_path_traversal(ui):
    """The dashboard serves one fixed asset directory, never the filesystem."""
    url, _ = ui
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(f"{url}/../../../../etc/passwd", timeout=5)
    assert excinfo.value.code == 404


def test_start_ui_is_idempotent_and_stop_is_safe_twice():
    import batcher as bt

    try:
        first = bt.start_ui(port=0)
        assert bt.start_ui(port=0) == first  # does not bind a second port
        assert bt.ui_url() == first
    finally:
        bt.stop_ui()
        bt.stop_ui()
    assert bt.ui_url() is None


# --- theme: capability detection and degradation ----------------------------


class _Stream(io.StringIO):
    """A StringIO with a settable `encoding`, which the real class does not allow."""

    def __init__(self, encoding: str = "utf-8") -> None:
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding


@pytest.mark.parametrize(
    ("env", "depth"),
    [
        ({"COLORTERM": "truecolor", "TERM": "xterm-256color"}, 24),
        ({"TERM": "xterm-256color"}, 8),
        ({"TERM": "xterm"}, 4),
        ({"TERM": "dumb"}, 0),
        ({"TERM": "xterm", "NO_COLOR": "1"}, 0),
    ],
)
def test_detect_reads_the_published_color_conventions(env, depth, monkeypatch):
    names = ("COLORTERM", "TERM", "TERM_PROGRAM", "NO_COLOR", "FORCE_COLOR", "CLICOLOR_FORCE")
    for key in names:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    palette, _ = detect(_Stream())
    assert palette.depth == depth


def test_non_utf8_stream_gets_ascii_glyphs(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    _, glyphs = detect(_Stream("ascii"))
    assert glyphs.unicode is False
    assert glyphs.full == "#"


def test_uncolored_palette_emits_no_escapes(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    palette, _ = detect(_Stream())
    assert palette.accent == "" and palette.reset == "" and palette.ramp(0.5) == ""


def _bar_of(fraction, monkeypatch, env=None):
    for key in ("COLORTERM", "TERM", "NO_COLOR"):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {"NO_COLOR": "1", "TERM": "xterm"}).items():
        monkeypatch.setenv(key, value)
    from batcher.observe.console import bar
    from batcher.observe.theme import detect

    palette, glyphs = detect(_Stream())
    return bar(fraction, 24, palette, glyphs, frame=3)


def test_bar_fills_proportionally(monkeypatch):
    empty, half, full = (_bar_of(f, monkeypatch) for f in (0.0, 0.5, 1.0))
    assert empty.count("█") == 0
    assert 0 < half.count("█") < full.count("█")
    assert full.count("░") == 0


def test_bar_uses_eighth_cells_for_sub_cell_progress(monkeypatch):
    """The smoothness claim: two fractions inside one cell must render differently."""
    monkeypatch.setenv("TERM", "xterm-256color")
    from batcher.observe.console import bar
    from batcher.observe.theme import detect

    palette, glyphs = detect(_Stream())
    assert bar(0.605, 24, palette, glyphs, 0) != bar(0.620, 24, palette, glyphs, 0)


def test_unknown_total_renders_an_indeterminate_sweep_not_a_fake_percentage(monkeypatch):
    bar = _bar_of(None, monkeypatch)
    assert "%" not in bar
    assert any(shade in bar for shade in "█▓▒░")


def test_reporter_reports_live_streaming_progress(bus):
    """`iter_batches` is the one path that can report progress while it runs."""
    stream = _Stream()
    reporter = ConsoleReporter(stream=stream, live=False)
    reporter.handle(events.Event(events.QUERY_START, 1.0, 1.0, "q1", "", {"label": "filter"}))
    reporter.handle(events.Event(events.PROGRESS, 1.1, 1.1, "q1", "", {"rows": 4096}))
    reporter.handle(events.Event(events.PROGRESS, 1.2, 1.2, "q1", "", {"rows": 4096}))
    reporter.handle(
        events.Event(
            events.QUERY_END, 2.0, 2.0, "q1", "", {"ok": True, "rows": 8192, "total_ms": 50.0}
        )
    )
    assert "8.2K rows" in stream.getvalue()


def test_logfmt_quotes_only_values_containing_spaces(bus):
    stream = _Stream()
    reporter = ConsoleReporter(stream=stream, live=False)
    reporter.handle(
        events.Event(
            events.LOG,
            1.0,
            1.0,
            "",
            "kyber",
            {
                "level": "INFO",
                "message": "rule applied",
                "fields": {"rule": "pushdown", "note": "two words", "ok": True},
            },
        )
    )
    out = stream.getvalue()
    assert "rule=pushdown" in out
    assert 'note="two words"' in out
    assert "ok=true" in out


# --- pipelines, DAG, insights, and system -----------------------------------


def test_runs_of_one_shape_group_into_a_pipeline(bus):
    """A pipeline is every run of the same plan shape — the unit a person thinks in."""
    store = ActivityStore()
    for i in range(3):
        _feed(
            store, events.QUERY_START, query_id=f"q{i}", fields={"label": "agg", "signature": "abc"}
        )
        _feed(
            store,
            events.QUERY_END,
            query_id=f"q{i}",
            fields={"ok": True, "total_ms": 10.0 + i, "rows": 5},
        )
    _feed(store, events.QUERY_START, query_id="other", fields={"label": "join", "signature": "xyz"})
    _feed(
        store, events.QUERY_END, query_id="other", fields={"ok": True, "total_ms": 99.0, "rows": 1}
    )

    pipelines = {p["signature"]: p for p in store.pipelines()}
    assert pipelines["abc"]["runs"] == 3
    assert pipelines["abc"]["recent_ms"] == [10.0, 11.0, 12.0]  # oldest → newest
    assert pipelines["xyz"]["runs"] == 1
    assert store.summary()["n_pipelines"] == 2


def test_an_unsigned_query_is_its_own_pipeline(bus):
    """Unsignable plans must not collapse into one meaningless shared bucket."""
    store = ActivityStore()
    for i in range(2):
        _feed(store, events.QUERY_START, query_id=f"q{i}", fields={"label": "x"})
        _feed(store, events.QUERY_END, query_id=f"q{i}", fields={"ok": True})
    assert len(store.pipelines()) == 2


def test_dag_reuses_the_profile_walk_so_op_ids_match():
    """The DAG's node ids must be the same ids the engine measured against."""
    from batcher.observe.dag import build_dag
    from batcher.plan.profile import walk_ir

    ir = {
        "op": "aggregate",
        "input": {
            "op": "hash_join",
            "left": {"op": "scan", "source_id": 0},
            "right": {"op": "scan", "source_id": 1},
            "left_keys": ["k"],
            "join_type": "inner",
        },
        "group_keys": [{"alias": "r"}],
        "aggregates": [{"func": "sum"}],
    }
    ops = [{"op_id": 1, "measured": True, "rows_out": 42, "elapsed_ms": 7.0}]
    dag = build_dag(ir, ops)
    assert [n["kind"] for n in dag["nodes"]] == [k for _d, n in walk_ir(ir) for k in [n["op"]]]
    join = next(n for n in dag["nodes"] if n["op_id"] == 1)
    assert (join["kind"], join["rows_out"], join["measured"]) == ("hash_join", 42, True)
    assert join["detail"] == "inner on k"


def test_dag_does_not_walk_a_predicate_as_an_operator():
    """A binary expression carries both `e` and `op`; treating it as a node shifts every id."""
    from batcher.observe.dag import build_dag

    ir = {
        "op": "filter",
        "input": {"op": "scan", "source_id": 0},
        "predicate": {
            "e": "binary",
            "op": "gt",
            "left": {"e": "col", "name": "x"},
            "right": {"e": "lit", "value": {"int": 5}},
        },
    }
    dag = build_dag(ir, [])
    assert [n["kind"] for n in dag["nodes"]] == ["filter", "scan"]
    assert dag["nodes"][0]["detail"] == "x > 5"


def test_dag_lays_a_join_out_over_both_of_its_children():
    from batcher.observe.dag import build_dag

    ir = {"op": "hash_join", "left": {"op": "scan"}, "right": {"op": "scan"}, "join_type": "inner"}
    dag = build_dag(ir, [])
    by_kind = {n["op_id"]: n for n in dag["nodes"]}
    assert dag["width"] == 2
    # The join sits between its two children, and above them.
    assert by_kind[0]["column"] == pytest.approx(0.5)
    assert by_kind[0]["row"] > by_kind[1]["row"]


def test_dag_of_a_missing_plan_is_empty_not_an_error():
    from batcher.observe.dag import build_dag

    # Same *keys* as a populated graph, so a renderer never has to test for the empty case
    # separately — only the values differ.
    assert build_dag(None, []) == {
        "nodes": [],
        "edges": [],
        "width": 0,
        "depth": 0,
        "critical_path": [],
        "stages": 0,
    }


def test_insights_are_silent_on_a_healthy_run():
    from batcher.observe.insights import derive_insights

    healthy = {
        "total_ms": 100.0,
        "rows": 1000,
        "ops": [
            {
                "measured": True,
                "kind": "scan",
                "rows_out": 1000,
                "elapsed_ms": 40.0,
                "cpu_util": 0.95,
                "est_error": 1.0,
            },
            {
                "measured": True,
                "kind": "aggregate",
                "rows_out": 1000,
                "elapsed_ms": 45.0,
                "cpu_util": 0.95,
                "est_error": 1.0,
            },
        ],
    }
    assert derive_insights(healthy) == []
    assert derive_insights(None) == []


def test_insights_flag_a_spill_with_its_volume():
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 500.0,
            "rows": 10,
            "ops": [
                {
                    "measured": True,
                    "kind": "sort",
                    "rows_out": 10,
                    "elapsed_ms": 500.0,
                    "spilled": True,
                    "spill_bytes": 5 * 1024 * 1024,
                }
            ],
        }
    )
    spill = next(i for i in found if i["rule"] == "operator-spilled")
    assert "5.0 MiB" in spill["evidence"]
    assert spill["severity"] == "warning"
    assert spill["action"]


def test_insights_flag_a_badly_wrong_cardinality_estimate():
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 200.0,
            "rows": 50000,
            "ops": [
                {
                    "measured": True,
                    "kind": "hash_join",
                    "rows_out": 50000,
                    "est_rows": 100.0,
                    "elapsed_ms": 200.0,
                    "est_error": 500.0,
                }
            ],
        }
    )
    assert any(i["rule"] == "cardinality-misestimate" for i in found)


def test_insights_ignore_a_trivially_short_run():
    """Sub-25ms runs are dominated by fixed control-plane cost; tuning them is noise."""
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 3.0,
            "rows": 1,
            "ops": [
                {
                    "measured": True,
                    "kind": "scan",
                    "rows_out": 1,
                    "elapsed_ms": 3.0,
                    "cpu_util": 0.01,
                }
            ],
        }
    )
    assert not any(i["rule"] in ("dominant-operator", "cpu-underutilized") for i in found)


def test_system_snapshot_reports_real_host_facts():
    from batcher.observe.system import system_snapshot

    snap = system_snapshot()
    assert snap["host"]["cpus"] >= 1
    assert snap["runtime"]["python"]
    assert isinstance(snap["host"]["gpus"], list)
    assert snap["cluster"]["attached"] in (True, False)
    assert "morsel_rows" in snap["config"]

    # The measured machine profile, including the fingerprint every learned parameter is keyed
    # by. Surfacing it is what answers "why did the optimizer start cold on this node?" — the
    # answer is almost always that the fingerprint differs from the one that did the learning.
    hardware = snap["hardware"]
    assert len(hardware["fingerprint"]) == 12
    assert hardware["label"]
    assert hardware["logical_cpus"] >= 1
    assert hardware["physical_cores"] >= 1
    assert hardware["numa_nodes"] >= 1
    assert hardware["page_bytes"] > 0
    assert isinstance(hardware["caches"], dict)


def test_the_system_panel_reports_the_process_budget_not_the_host():
    """The hardware panel must describe the machine the engine is planning for.

    Its core count always resolved cgroup quotas and affinity masks; the memory total and
    the physical-core count did not, and read `psutil` (or `SC_PHYS_PAGES`), which report the
    *host*. A panel pairing a cgroup-aware "2 cores" with a host "184 GiB" describes a machine
    nobody is running on, and the memory total is exactly the figure a spill verdict has to be
    read against.
    """
    from batcher._internal.hardware import machine_memory_bytes
    from batcher._internal.hardware.topology import physical_core_count
    from batcher.observe.system import system_snapshot

    host = system_snapshot()["host"]
    binding = machine_memory_bytes()
    if binding:
        assert host["memory_total_bytes"] == binding, (
            "the panel reports the host's RAM where the engine's ceiling is the cgroup limit"
        )
    assert host["cpus_physical"] == physical_core_count()
    # The pair has to stay coherent: a host-scoped "available" beside a cgroup-scoped
    # "total" can report more free memory than the process is allowed to hold at all.
    if host["memory_total_bytes"] and host["memory_available_bytes"]:
        assert host["memory_available_bytes"] <= host["memory_total_bytes"]


def test_a_gpu_report_with_no_reading_does_not_become_a_device_at_zero_percent():
    """A `GPU` event carrying no measurement must not render a Prometheus series.

    `dist.gpu.device_read` publishes a transfer-path report on the `GPU` kind. Folding it as a
    sample produced `batcher_gpu_utilization_percent{device="gpu0"} 0.0` -- a device at 0% and
    0 bytes of VRAM that nothing had measured. A monitoring system cannot tell that from a
    genuinely idle accelerator, which makes the fabricated zero worse than the absent series.
    """
    from batcher._internal import events
    from batcher.observe import (
        metrics_snapshot,
        prometheus_text,
        reset_metrics,
        start_metrics,
        stop_metrics,
    )

    # `stop_metrics` on the way out, not just `reset_metrics`: resetting zeroes the counters
    # and leaves the collector *attached*, and `events.listening()` is global state the engine
    # reads to decide whether optional work is worth doing. A test that starts collection and
    # never stops it switches that work on for every test after it in the same process, which
    # is how an absence-assertion elsewhere quietly stopped being able to fail. See the
    # `collecting` fixture in `test_metrics_exposition.py`, which records that incident.
    start_metrics()
    reset_metrics()
    try:
        events.publish(
            events.GPU,
            name="device_read",
            event="transfer_path",
            cufile_present=False,
            eligible=0,
        )
        assert metrics_snapshot()["gpu"]["devices"] == {}
        assert "batcher_gpu_utilization_percent" not in prometheus_text()

        # ... and a genuine sample is still exported.
        events.publish(events.GPU, device="0", util_pct=87.5, mem_used_bytes=1, mem_total_bytes=2)
        assert metrics_snapshot()["gpu"]["devices"]["0"]["util_pct"] == 87.5
        assert 'batcher_gpu_utilization_percent{device="0"} 87.5' in prometheus_text()
    finally:
        reset_metrics()
        stop_metrics()


def test_the_snapshot_does_not_carry_two_answers_for_the_same_machine():
    """The `host` and `hardware` blocks must not disagree about the same figure.

    The snapshot publishes a `hardware` block from `HardwareProfile` beside a `host` block
    assembled here, and they overlap on memory and on both core counts. They disagreed:
    `hardware.memory_bytes` was the binding ceiling and `host.memory_total_bytes` was the
    host's RAM, so one document reported two memory totals in adjacent sections, on the same
    panel. That is worse than either number alone, because a reader cannot tell which one the
    engine is actually planning against.
    """
    from batcher.observe.system import system_snapshot

    snap = system_snapshot()
    host, hardware = snap["host"], snap["hardware"]
    if hardware.get("memory_bytes"):
        assert host["memory_total_bytes"] == hardware["memory_bytes"]
    assert host["cpus"] == hardware["logical_cpus"]
    assert host["cpus_physical"] == hardware["physical_cores"]


def test_the_system_panel_degrades_rather_than_raising_without_psutil(monkeypatch):
    """No `psutil` means no live `available`, not a broken panel."""
    import builtins

    from batcher.observe import system

    real_import = builtins.__import__

    def no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("psutil is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_psutil)
    total, available = system._memory()
    assert available is None
    assert total is None or total > 0
    assert system._physical_cpus() >= 1


def test_ui_serves_pipelines_and_system(ui):
    url, store = ui
    _feed(store, events.QUERY_START, query_id="q1", fields={"label": "scan", "signature": "s1"})
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": True, "total_ms": 5.0, "rows": 9})
    assert _get(f"{url}/api/pipelines")["pipelines"][0]["signature"] == "s1"
    assert _get(f"{url}/api/system")["host"]["cpus"] >= 1


def test_operator_share_is_never_over_100_percent():
    """Regression: operators run concurrently, so their elapsed times sum past wall time.

    A wall-time denominator reported "hash_join is 199% of the runtime" on a real 16-thread
    run. One visibly impossible number discredits every other number on the page.
    """
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 38.2,  # wall time, less than the sum below because morsels run in parallel
            "rows": 3,
            "ops": [
                {"measured": True, "kind": "hash_join", "rows_out": 380070, "elapsed_ms": 76.1},
                {"measured": True, "kind": "aggregate", "rows_out": 3, "elapsed_ms": 21.1},
                {"measured": True, "kind": "filter", "rows_out": 380070, "elapsed_ms": 5.0},
            ],
        }
    )
    dominant = next(i for i in found if i["rule"] == "dominant-operator")
    assert dominant["detail"]["share"] <= 1.0
    assert "74% of operator time" in dominant["title"]


def test_an_aggregate_returning_few_rows_is_not_a_pushdown_miss():
    """Regression: a GROUP BY over 400K rows returning 4 is the aggregate doing its job."""
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 200.0,
            "rows": 4,
            "ops": [
                {"measured": True, "kind": "scan", "rows_out": 400_000, "elapsed_ms": 100.0},
                {"measured": True, "kind": "aggregate", "rows_out": 4, "elapsed_ms": 100.0},
            ],
        }
    )
    assert not any(i["rule"] == "selective-query" for i in found)


def test_a_selective_filter_still_reports_the_pushdown_opportunity():
    """The rule must stay useful for the shape it was written for."""
    from batcher.observe.insights import derive_insights

    found = derive_insights(
        {
            "total_ms": 200.0,
            "rows": 227,
            "ops": [
                {"measured": True, "kind": "scan", "rows_out": 400_000, "elapsed_ms": 190.0},
                {"measured": True, "kind": "filter", "rows_out": 227, "elapsed_ms": 10.0},
            ],
        }
    )
    assert any(i["rule"] == "selective-query" for i in found)


# --- cross-run analytics ----------------------------------------------------


def test_percentiles_use_nearest_rank_and_flag_small_samples():
    """Interpolating between two observed durations invents one that never happened."""
    from batcher.observe.analytics import percentiles

    p = percentiles([10, 20, 30, 40, 100])
    assert p["p50"] == 30 and p["max"] == 100 and p["count"] == 5
    assert p["reliable"] is True
    assert all(v in (10, 20, 30, 40, 100) for k, v in p.items() if k.startswith("p"))
    assert percentiles([5, 6])["reliable"] is False
    assert percentiles([]) == {"count": 0}


def test_throughput_series_keeps_empty_buckets():
    """A gap where nothing ran is information; dropping it draws a line through silence."""
    from batcher.observe.analytics import throughput_series

    series = throughput_series(
        [
            {"started_wall": 100.0, "total_ms": 100.0, "rows": 50, "status": "ok"},
            {"started_wall": 200.0, "total_ms": 100.0, "rows": 50, "status": "ok"},
        ],
        buckets=10,
    )
    assert len(series["buckets"]) == 10
    assert sum(b["runs"] for b in series["buckets"]) == 2
    assert any(b["runs"] == 0 for b in series["buckets"])


def test_operator_rollup_totals_by_kind():
    from batcher.observe.analytics import operator_rollup

    runs = [
        {
            "dag": {
                "nodes": [
                    {"kind": "hash_join", "measured": True, "elapsed_ms": 60.0, "rows_out": 10},
                    {"kind": "scan", "measured": True, "elapsed_ms": 20.0, "rows_out": 100},
                    {"kind": "scan", "measured": False, "elapsed_ms": 999.0, "rows_out": 0},
                ]
            }
        },
        {
            "dag": {
                "nodes": [
                    {"kind": "hash_join", "measured": True, "elapsed_ms": 20.0, "rows_out": 5}
                ]
            }
        },
    ]
    rollup = {r["kind"]: r for r in operator_rollup(runs)}
    assert rollup["hash_join"]["total_ms"] == 80.0
    assert rollup["hash_join"]["runs"] == 2
    assert rollup["hash_join"]["share"] == pytest.approx(0.8)
    assert rollup["scan"]["total_ms"] == 20.0  # the unmeasured node is excluded


def test_compare_matches_steps_by_plan_position():
    from batcher.observe.analytics import compare_runs

    a = {
        "signature": "s",
        "total_ms": 100.0,
        "rows": 5,
        "dag": {
            "nodes": [
                {"op_id": 0, "kind": "sort", "elapsed_ms": 10.0, "rows_out": 5},
                {"op_id": 1, "kind": "scan", "elapsed_ms": 90.0, "rows_out": 900},
            ]
        },
    }
    b = {
        "signature": "s",
        "total_ms": 50.0,
        "rows": 5,
        "dag": {
            "nodes": [
                {"op_id": 0, "kind": "sort", "elapsed_ms": 10.0, "rows_out": 5},
                {"op_id": 1, "kind": "scan", "elapsed_ms": 40.0, "rows_out": 900},
            ]
        },
    }
    cmp = compare_runs(a, b)
    assert cmp["ok"]
    assert cmp["steps"][0]["kind"] == "scan"  # biggest change first
    assert cmp["steps"][0]["delta_ms"] == -50.0
    assert cmp["steps"][0]["ratio"] == pytest.approx(40 / 90)


def test_compare_refuses_runs_of_different_shapes():
    """Diffing steps across different plans would line up unrelated operators."""
    from batcher.observe.analytics import compare_runs

    cmp = compare_runs({"signature": "a", "total_ms": 1.0}, {"signature": "b", "total_ms": 2.0})
    assert cmp["ok"] is False
    assert "different plan shapes" in cmp["reason"]
    assert cmp["steps"] == []
    assert cmp["totals"]  # whole-run numbers are still comparable


def test_health_reports_checks_with_actions():
    from batcher.observe.analytics import health_report

    report = health_report(
        [{"status": "error"}, {"status": "ok"}],
        [{"dag": {"nodes": [{"spilled": True, "spill_bytes": 1024}]}}],
        {"host": {"memory_total_bytes": 100, "memory_available_bytes": 2}},
    )
    assert report["status"] == "critical"
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["Failures"]["status"] == "critical"
    assert by_name["Spilling"]["status"] == "warn"
    assert by_name["Host memory"]["status"] == "critical"
    assert all(c["action"] for c in report["checks"] if c["status"] != "ok")


def test_health_is_ok_on_a_clean_session():
    from batcher.observe.analytics import health_report

    report = health_report(
        [{"status": "ok"}],
        [{"dag": {"nodes": [{"spilled": False}]}}],
        {"host": {"memory_total_bytes": 100, "memory_available_bytes": 60}},
    )
    assert report["status"] == "ok"
    assert report["uptime_s"] >= 0


def test_the_estimate_check_does_not_vouch_for_estimates_nobody_made():
    """A clean estimate verdict needs evidence, not merely an absence of bad news.

    The check counted only the steps that *missed*, so with nothing to count it reported the
    optimizer accurate -- on a process that had never profiled a run. Its two siblings say
    "No runs yet" and "No run spilled", and the memory check omits itself entirely when it
    cannot read the host, so this was the one place the panel vouched for a property nobody
    had measured. That is the reading an operator cannot recover from: a warning invites a
    look, and a clean bill does not.
    """
    from batcher.observe.analytics import health_report

    def _estimates(details):
        report = health_report([], details, {})
        return {c["name"]: c for c in report["checks"]}["Plan estimates"]

    # Nothing profiled at all, and a run whose steps carried no estimate: both are absence.
    assert _estimates([])["detail"] == "No estimates recorded yet"
    assert _estimates([{"dag": {"nodes": [{"kind": "scan"}]}}])["detail"] == (
        "No estimates recorded yet"
    )
    # A step that did carry one, and was accurate, is what earns the clean verdict.
    good = _estimates([{"dag": {"nodes": [{"est_error": 1.2}]}}])
    assert good["detail"] == "Estimates were within 10x"
    assert good["status"] == "ok"
    # ... and a bad one still warns, so the absence case did not swallow the signal.
    bad = _estimates([{"query_id": "q", "dag": {"nodes": [{"est_error": 50.0}]}}])
    assert bad["status"] == "warn"
    assert "missed their row estimate" in bad["detail"]


def test_ui_serves_every_analytics_route(ui):
    url, store = ui
    _feed(store, events.QUERY_START, query_id="q1", fields={"label": "scan", "signature": "s1"})
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": True, "total_ms": 5.0, "rows": 9})
    assert _get(f"{url}/api/health")["status"] in {"ok", "warn", "critical"}
    assert "buckets" in _get(f"{url}/api/timeseries")
    assert "operators" in _get(f"{url}/api/operators")
    assert _get(f"{url}/api/compare?a=q1&b=q1")["ok"] is True
    assert _get(f"{url}/api/summary")["percentiles"]["count"] == 1


def test_run_detail_carries_its_siblings_from_the_api(bus):
    from batcher.observe.store import ActivityStore

    store = ActivityStore()
    for i in range(3):
        _feed(
            store, events.QUERY_START, query_id=f"q{i}", fields={"label": "agg", "signature": "s"}
        )
        _feed(
            store,
            events.QUERY_END,
            query_id=f"q{i}",
            fields={"ok": True, "total_ms": 10.0 + i, "rows": 1},
        )
    detail = store.query("q1")
    assert len(detail["siblings"]) == 3
    assert {s["query_id"] for s in detail["siblings"]} == {"q0", "q1", "q2"}


def test_every_firing_health_check_links_to_the_runs_behind_it():
    """A verdict you cannot click through to is a dead end.

    Asserted for *every* firing check rather than a sample: two of the three were silently
    missing their run list, and a test that only checked one would have passed anyway.
    """
    from batcher.observe.analytics import health_report

    report = health_report(
        [{"status": "error", "query_id": "bad-run"}],
        [
            {"query_id": "spilly", "dag": {"nodes": [{"spilled": True, "spill_bytes": 1}]}},
            {"query_id": "guessy", "dag": {"nodes": [{"est_error": 40.0}]}},
        ],
        {},
    )
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["Failures"]["runs"] == ["bad-run"]
    assert by_name["Spilling"]["runs"] == ["spilly"]
    assert by_name["Plan estimates"]["runs"] == ["guessy"]
    for check in report["checks"]:
        if check["status"] != "ok":
            assert check["runs"], f"{check['name']} fired but links to nothing"


def test_operator_rollup_points_at_its_worst_run():
    from batcher.observe.analytics import operator_rollup

    rows = operator_rollup(
        [
            {
                "query_id": "fast",
                "dag": {"nodes": [{"kind": "sort", "measured": True, "elapsed_ms": 5.0}]},
            },
            {
                "query_id": "slow",
                "dag": {"nodes": [{"kind": "sort", "measured": True, "elapsed_ms": 90.0}]},
            },
        ]
    )
    assert rows[0]["slowest_run"] == "slow"
    assert set(rows[0]["example_runs"]) == {"fast", "slow"}


def test_failures_group_by_cause_not_by_run():
    """Twenty failures are usually one bug; a list of twenty rows hides that."""
    from batcher.observe.analytics import failure_groups

    groups = failure_groups(
        [
            {
                "status": "error",
                "query_id": "a",
                "error": "RuntimeError: model not loaded",
                "started_wall": 10,
            },
            {
                "status": "error",
                "query_id": "b",
                "error": "RuntimeError: model not loaded",
                "started_wall": 20,
            },
            {
                "status": "error",
                "query_id": "c",
                "error": "PlanError: unknown column",
                "started_wall": 30,
            },
            {"status": "ok", "query_id": "d"},
        ]
    )
    assert [g["count"] for g in groups] == [2, 1]
    assert groups[0]["runs"] == ["a", "b"]
    assert groups[0]["first_wall"] == 10 and groups[0]["last_wall"] == 20


def test_pipeline_report_separates_chronic_from_occasional():
    """A finding seen every run deserves a fix; seen once it is often just a cold cache."""
    from batcher.observe.analytics import pipeline_report

    runs = [
        {
            "signature": "s",
            "dag": {
                "nodes": [
                    {
                        "op_id": 0,
                        "kind": "hash_join",
                        "measured": True,
                        "elapsed_ms": 50.0,
                        "on_critical_path": True,
                    },
                    {
                        "op_id": 1,
                        "kind": "scan",
                        "measured": True,
                        "elapsed_ms": 5.0,
                        "on_critical_path": i == 0,
                    },
                ]
            },
            "insights": (
                [
                    {
                        "rule": "operator-spilled",
                        "title": "Spilled",
                        "severity": "warning",
                        "action": "x",
                    }
                ]
                if i < 3
                else []
            ),
        }
        for i in range(4)
    ]
    report = pipeline_report("s", runs)
    assert report["runs"] == 4
    join = next(s for s in report["steps"] if s["kind"] == "hash_join")
    assert join["critical_share"] == 1.0  # on the critical path every run
    scan = next(s for s in report["steps"] if s["kind"] == "scan")
    assert scan["critical_share"] == 0.25  # only sometimes
    recurring = report["recurring"][0]
    assert recurring["count"] == 3 and recurring["chronic"] is True


def test_pipeline_report_ignores_other_pipelines():
    from batcher.observe.analytics import pipeline_report

    report = pipeline_report("mine", [{"signature": "theirs", "dag": {"nodes": []}}])
    assert report["runs"] == 0 and report["steps"] == []


def test_ui_serves_the_failure_and_pipeline_routes(ui):
    url, store = ui
    _feed(store, events.QUERY_START, query_id="q1", fields={"label": "scan", "signature": "s1"})
    _feed(store, events.QUERY_END, query_id="q1", fields={"ok": False, "error": "boom"})
    assert _get(f"{url}/api/failures")["groups"][0]["count"] == 1
    assert "recurring" in _get(f"{url}/api/pipeline?signature=s1")


def test_pipeline_dag_reports_typical_cost_not_one_run():
    from batcher.observe.analytics import pipeline_report

    runs = [
        {
            "signature": "s",
            "query_id": f"q{i}",
            "total_ms": 10.0,
            "dag": {
                "nodes": [
                    {
                        "op_id": 0,
                        "kind": "sort",
                        "measured": True,
                        "elapsed_ms": 10.0 * (i + 1),
                        "on_critical_path": True,
                        "column": 0,
                        "row": 0,
                        "depth": 0,
                    }
                ],
                "edges": [],
                "width": 1,
                "depth": 1,
                "critical_path": [0],
            },
        }
        for i in range(4)
    ]
    node = pipeline_report("s", runs)["dag"]["nodes"][0]
    assert node["samples"] == 4
    assert node["mean_ms"] == 25.0  # (10+20+30+40)/4, not any single run
    assert node["max_ms"] == 40.0
    assert node["critical_share"] == 1.0
    assert node["elapsed_ms"] == node["mean_ms"]  # the ramp encodes typical cost
    assert node["percentiles"]["count"] == 4


def test_the_matrix_compares_each_step_against_its_own_median():
    """A slow cell must stand out whether the step takes microseconds or minutes."""
    from batcher.observe.analytics import pipeline_report

    runs = [
        {
            "signature": "s",
            "query_id": f"q{i}",
            "started_wall": float(i),
            "status": "ok",
            "dag": {
                "nodes": [
                    {
                        "op_id": 0,
                        "kind": "scan",
                        "measured": True,
                        "elapsed_ms": 1.0,
                        "column": 0,
                        "row": 0,
                        "depth": 0,
                    },
                    {
                        "op_id": 1,
                        "kind": "sort",
                        "measured": True,
                        "elapsed_ms": 1000.0 if i < 3 else 4000.0,
                        "column": 0,
                        "row": 1,
                        "depth": 0,
                    },
                ],
                "edges": [],
                "width": 1,
                "depth": 2,
                "critical_path": [],
            },
        }
        for i in range(4)
    ]
    grid = pipeline_report("s", runs)["grid"]
    assert [s["kind"] for s in grid["steps"]] == ["scan", "sort"]
    assert len(grid["runs"]) == 4
    slow = next(c for c in grid["cells"] if c["op_id"] == 1 and c["run"] == 3)
    assert slow["ratio"] == pytest.approx(4.0)  # 4x its own median, despite being the big step
    steady = next(c for c in grid["cells"] if c["op_id"] == 0 and c["run"] == 3)
    assert steady["ratio"] == pytest.approx(1.0)


def test_a_step_missing_from_a_run_is_absent_not_zero():
    """A cell with no measurement must read as "no data", not as an instantaneous step."""
    from batcher.observe.analytics import pipeline_report

    runs = [
        {
            "signature": "s",
            "query_id": "a",
            "dag": {
                "nodes": [
                    {
                        "op_id": 0,
                        "kind": "scan",
                        "measured": True,
                        "elapsed_ms": 5.0,
                        "column": 0,
                        "row": 0,
                        "depth": 0,
                    },
                    {
                        "op_id": 1,
                        "kind": "sort",
                        "measured": True,
                        "elapsed_ms": 9.0,
                        "column": 0,
                        "row": 1,
                        "depth": 0,
                    },
                ],
                "edges": [],
                "critical_path": [],
            },
        },
        {
            "signature": "s",
            "query_id": "b",
            "dag": {
                "nodes": [
                    {
                        "op_id": 0,
                        "kind": "scan",
                        "measured": True,
                        "elapsed_ms": 5.0,
                        "column": 0,
                        "row": 0,
                        "depth": 0,
                    }
                ],
                "edges": [],
                "critical_path": [],
            },
        },
    ]
    grid = pipeline_report("s", runs)["grid"]
    missing = next(c for c in grid["cells"] if c["op_id"] == 1 and c["run"] == 1)
    assert missing["elapsed_ms"] is None and missing["ratio"] is None


def _util_profile(cpu_util=0.95, peak_rss=0, budget=0, spilled=False):
    """One long, measured operator — the shape the utilization rules read."""
    op = {
        "measured": True,
        "kind": "hash_join",
        "rows_out": 1000,
        "elapsed_ms": 5000.0,
        "cpu_util": cpu_util,
        "est_error": 1.0,
    }
    if peak_rss:
        op["peak_rss_bytes"] = peak_rss
    if spilled:
        op |= {"spilled": True, "spill_bytes": 1 << 30}
    return {"total_ms": 5000.0, "ops": [op], "memory_budget_bytes": budget}


def _rules(profile):
    from batcher.observe.insights import derive_insights

    return {i["rule"] for i in derive_insights(profile)}


def test_idle_cpu_blames_the_box_when_the_box_is_oversubscribed(monkeypatch):
    # Idle cores have two causes with opposite fixes. Telling a user whose box is at 3x load to
    # go re-partition their input sends them to tune a query that was never the problem.
    from batcher.observe.insights import resources

    monkeypatch.setattr(resources, "cpu_contention", lambda: {"load_per_core": 3.0})
    found = _rules(_util_profile(cpu_util=0.1))
    assert "cpu-contended" in found
    assert "cpu-underutilized" not in found  # the contended finding replaces it, not adds to it


def test_idle_cpu_blames_the_quota_when_the_cgroup_is_throttling(monkeypatch):
    from batcher.observe.insights import resources

    monkeypatch.setattr(
        resources, "cpu_contention", lambda: {"load_per_core": 0.2, "throttled_ratio": 0.4}
    )
    assert "cpu-throttled" in _rules(_util_profile(cpu_util=0.1))


def test_idle_cpu_blames_the_plan_only_on_a_quiet_box(monkeypatch):
    from batcher.observe.insights import resources

    monkeypatch.setattr(
        resources, "cpu_contention", lambda: {"load_per_core": 0.3, "throttled_ratio": 0.0}
    )
    found = _rules(_util_profile(cpu_util=0.1))
    assert "cpu-underutilized" in found
    assert not {"cpu-contended", "cpu-throttled"} & found


def test_the_target_memory_band_is_not_reported_as_a_problem():
    # The engine targets >80% memory utilization, so warning at 80% would flag success and
    # train the user to ignore the panel. Only the spill-risk band above `hard_limit` speaks.
    budget = 27 << 30
    assert "memory-headroom" not in _rules(_util_profile(peak_rss=24 << 30, budget=budget))  # 89%
    assert "memory-headroom" in _rules(_util_profile(peak_rss=25 << 30, budget=budget))  # 93%


def test_spilling_with_most_of_memory_unused_is_a_warning():
    # Spilling is decided before execution from an estimate, so an over-estimate spills a query
    # that would have fit. That is an estimate bug, and is worth separating from ordinary spill.
    found = _rules(_util_profile(peak_rss=2 << 30, budget=27 << 30, spilled=True))
    assert "spilled-with-headroom" in found


def test_an_oversized_budget_is_only_an_info_finding():
    found = _rules(_util_profile(peak_rss=1 << 30, budget=27 << 30))
    assert "memory-underused" in found
    assert "spilled-with-headroom" not in found


def test_the_analytics_package_exposes_one_flat_surface():
    """`analytics` was one module and is now a package split on responsibility seams. The
    split must be invisible to callers: same names, same signatures, one import path.

    Without this, a future re-split can quietly move a function to a submodule and leave the
    façade re-exporting something subtly different.
    """
    import inspect

    from batcher.observe import analytics

    assert sorted(analytics.__all__) == [
        "compare_runs",
        "failure_groups",
        "health_report",
        "operator_rollup",
        "percentiles",
        "pipeline_report",
        "throughput_series",
    ]
    # Every exported name resolves to a callable, and nothing public leaks that is not in
    # __all__ — the façade is a curated surface, not whatever happened to be imported.
    public = {
        n for n in dir(analytics) if not n.startswith("_") and callable(getattr(analytics, n))
    }
    assert public == set(analytics.__all__)
    for name in analytics.__all__:
        assert inspect.isfunction(getattr(analytics, name)), f"{name} should be a function"


def _profile(total_ms: float, ops: list[dict]) -> dict:
    return {"total_ms": total_ms, "ops": [{"measured": True, **op} for op in ops]}


def _rules(profile: dict) -> set[str]:
    from batcher.observe.insights import derive_insights

    return {i["rule"] for i in derive_insights(profile)}


def test_an_exploding_join_is_reported():
    """A join emitting far more rows than it consumed means a non-unique key on both sides.
    It is invisible in a plan's *structure* — the node count is identical whether it emitted
    a thousand rows or a billion — so only the row counts can surface it."""
    fires = _profile(
        100.0,
        [
            {
                "op_id": 0,
                "kind": "hash_join",
                "rows_in": 10_000,
                "rows_out": 500_000,
                "elapsed_ms": 60.0,
            },
        ],
    )
    assert "exploding-join" in _rules(fires)
    # A join that reduces rows, which is the normal case, must stay quiet.
    quiet = _profile(
        100.0,
        [
            {
                "op_id": 0,
                "kind": "hash_join",
                "rows_in": 10_000,
                "rows_out": 9_000,
                "elapsed_ms": 60.0,
            },
        ],
    )
    assert "exploding-join" not in _rules(quiet)
    # Small joins are noise, not findings.
    tiny = _profile(
        100.0,
        [
            {"op_id": 0, "kind": "hash_join", "rows_in": 10, "rows_out": 900, "elapsed_ms": 60.0},
        ],
    )
    assert "exploding-join" not in _rules(tiny)


def test_a_selective_filter_running_after_costly_work_is_reported():
    """The cost is not the filter — it is everything beneath it that processed rows which
    were never going to survive."""
    fires = _profile(
        200.0,
        [
            {
                "op_id": 0,
                "kind": "filter",
                "rows_in": 100_000,
                "rows_out": 1_000,
                "elapsed_ms": 5.0,
            },
            {
                "op_id": 1,
                "kind": "hash_join",
                "rows_in": 100_000,
                "rows_out": 100_000,
                "elapsed_ms": 120.0,
            },
        ],
    )
    assert "late-filter" in _rules(fires)
    # A selective filter sitting directly above a scan is exactly where it belongs.
    quiet = _profile(
        200.0,
        [
            {
                "op_id": 0,
                "kind": "filter",
                "rows_in": 100_000,
                "rows_out": 1_000,
                "elapsed_ms": 5.0,
            },
            {
                "op_id": 1,
                "kind": "scan",
                "rows_in": 100_000,
                "rows_out": 100_000,
                "elapsed_ms": 120.0,
            },
        ],
    )
    assert "late-filter" not in _rules(quiet)


def test_time_spread_across_many_steps_gets_the_opposite_advice():
    """No single step to attack means the win is doing less work, not faster work — the
    opposite remedy from a dominant operator, so it needs its own finding."""
    spread = _profile(
        200.0,
        [
            {"op_id": i, "kind": "project", "rows_in": 10, "rows_out": 10, "elapsed_ms": 10.0}
            for i in range(8)
        ],
    )
    assert "long-tail" in _rules(spread)
    # One step owning the time is the other shape, and must not claim a long tail.
    concentrated = _profile(
        200.0,
        [
            {"op_id": 0, "kind": "sort", "rows_in": 10, "rows_out": 10, "elapsed_ms": 180.0},
            *[
                {"op_id": i, "kind": "project", "rows_in": 10, "rows_out": 10, "elapsed_ms": 1.0}
                for i in range(1, 8)
            ],
        ],
    )
    assert "long-tail" not in _rules(concentrated)


def test_a_run_that_barely_touched_its_steps_says_so():
    """Otherwise the reader hunts for a slow operator that does not exist."""
    overhead = _profile(
        50.0,
        [
            {"op_id": 0, "kind": "scan", "rows_in": 5, "rows_out": 5, "elapsed_ms": 1.0},
        ],
    )
    assert "planning-dominates" in _rules(overhead)
    busy = _profile(
        100.0,
        [
            {"op_id": 0, "kind": "scan", "rows_in": 5, "rows_out": 5, "elapsed_ms": 95.0},
        ],
    )
    assert "planning-dominates" not in _rules(busy)


def test_every_insight_carries_a_rule_title_evidence_and_action():
    """A finding without an action is an observation, and the reader still has to work out
    what to do. Each rule must name itself so a false positive is reportable."""
    from batcher.observe.insights import derive_insights

    profile = _profile(
        200.0,
        [
            {
                "op_id": 0,
                "kind": "hash_join",
                "rows_in": 10_000,
                "rows_out": 500_000,
                "elapsed_ms": 120.0,
                "spilled": True,
                "spill_bytes": 2**20,
            },
            {
                "op_id": 1,
                "kind": "filter",
                "rows_in": 100_000,
                "rows_out": 1_000,
                "elapsed_ms": 5.0,
            },
        ],
    )
    found = derive_insights(profile)
    assert found, "this profile should produce findings"
    for i in found:
        for field in ("rule", "title", "evidence", "action", "severity"):
            assert i.get(field), f"{i.get('rule')} is missing {field}"
        assert i["severity"] in {"critical", "warning", "info"}
    severities = [i["severity"] for i in found]
    order = {"critical": 0, "warning": 1, "info": 2}
    assert severities == sorted(severities, key=lambda s: order[s]), "most severe first"


# --- ML-pipeline stage findings ------------------------------------------------------
# A batch-inference pipeline produces no engine metrics, so until the orchestrator started
# measuring its stages there was nothing for any rule to read. These pin the three findings
# that became possible: a starved GPU, an opaque plan, and a fan-out stage.


def _rules(profile):
    from batcher.observe.insights import derive_insights

    return {i["rule"] for i in derive_insights(profile)}


def _stage(op_id, kind, **fields):
    base = {
        "measured": True,
        "op_id": op_id,
        "kind": kind,
        "rows_in": 1000,
        "rows_out": 1000,
        "elapsed_ms": 10.0,
        "cpu_util": 0.95,
        "backend": "",
    }
    return {**base, **fields}


def test_a_cpu_stage_out_costing_the_gpu_stage_it_feeds_is_named():
    """The field guides' #1 cause of low GPU utilization, and it is invisible in a plan:
    the pipeline is correct, the device is simply idle."""
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [
            _stage(0, "MapBatches", elapsed_ms=100.0, backend="gpu"),
            _stage(1, "MapBatches", elapsed_ms=400.0),
            _stage(2, "Scan"),
        ],
    }
    assert "gpu-starved" in _rules(profile)


def test_a_balanced_cpu_gpu_pipeline_stays_silent():
    """Overlapping hides CPU work up to the GPU stage's own cost; only genuine excess is a
    finding. Firing here would train users to ignore the one reading that matters."""
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [
            _stage(0, "MapBatches", elapsed_ms=400.0, backend="gpu"),
            _stage(1, "MapBatches", elapsed_ms=200.0),
            _stage(2, "Scan"),
        ],
    }
    assert "gpu-starved" not in _rules(profile)


def test_a_pure_inference_pipeline_is_not_told_to_use_expressions():
    """A plan that is only UDFs has no relational half to speed up and nothing to push a
    predicate through, so the advice would be noise."""
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [_stage(0, "MapBatches", elapsed_ms=500.0), _stage(1, "Scan")],
    }
    assert "udf-dominates" not in _rules(profile)


def test_a_udf_owning_a_mixed_plan_is_named():
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [
            _stage(0, "Aggregate", elapsed_ms=20.0),
            _stage(1, "MapBatches", elapsed_ms=400.0),
            _stage(2, "Scan"),
        ],
    }
    assert "udf-dominates" in _rules(profile)


def test_a_fan_out_stage_is_named_with_its_multiplier():
    from batcher.observe.insights import derive_insights

    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [
            _stage(0, "MapBatches", rows_in=2000, rows_out=20000, elapsed_ms=50.0),
            _stage(1, "Scan"),
        ],
    }
    found = [i for i in derive_insights(profile) if i["rule"] == "row-exploding-stage"]
    assert len(found) == 1
    assert found[0]["detail"]["rows_out"] == 20000


def test_a_stage_that_merely_filters_is_not_called_an_explosion():
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "ops": [
            _stage(0, "MapBatches", rows_in=2000, rows_out=500, elapsed_ms=50.0),
            _stage(1, "Scan"),
        ],
    }
    assert "row-exploding-stage" not in _rules(profile)


def test_findings_are_not_silent_on_a_distributed_run():
    """A distributed run measures the *workers*, not the driver tree. Reading only the
    driver tree made every rule go quiet on exactly the runs that most need them — a spill
    or a starved GPU on a cluster costs more than the same finding on one node."""
    profile = {
        "total_ms": 1000.0,
        "rows": 1000,
        "distributed": True,
        "ops": [{"measured": False, "op_id": 0, "kind": "Aggregate"}],
        "worker_ops": [
            _stage(0, "MapBatches", elapsed_ms=100.0, backend="gpu"),
            _stage(1, "MapBatches", elapsed_ms=400.0),
        ],
    }
    assert "gpu-starved" in _rules(profile)


def test_a_profile_with_no_measurements_anywhere_stays_empty():
    """The fallback must not turn "nothing ran" into a finding."""
    profile = {
        "total_ms": 1.0,
        "rows": 0,
        "ops": [{"measured": False, "op_id": 0, "kind": "Scan"}],
        "worker_ops": [],
    }
    assert _rules(profile) == set()


def test_a_per_row_map_is_distinguished_from_a_batch_map():
    """`map` and `map_batches` are the same operator to the engine — `map` lowers to
    `map_batches` over a row loop — so only the profile can tell them apart. Without that
    the run cannot report the 10-100x row-at-a-time cost the field guides put first."""
    profile = {
        "total_ms": 1000.0,
        "rows": 50000,
        "ops": [
            _stage(0, "MapRows", rows_in=50000, rows_out=50000, elapsed_ms=800.0),
            _stage(1, "Scan", rows_in=50000, rows_out=50000, elapsed_ms=10.0),
        ],
    }
    assert "per-row-map" in _rules(profile)


def test_a_batch_map_is_never_called_per_row():
    profile = {
        "total_ms": 1000.0,
        "rows": 50000,
        "ops": [
            _stage(0, "MapBatches", rows_in=50000, rows_out=50000, elapsed_ms=800.0),
            _stage(1, "Scan", rows_in=50000, rows_out=50000, elapsed_ms=10.0),
        ],
    }
    assert "per-row-map" not in _rules(profile)


def test_a_small_per_row_map_stays_quiet():
    """Per-row is sometimes exactly right — row-shaped work, or an async per-row API call.
    Firing on every `map` is how a reader learns to ignore the section."""
    profile = {
        "total_ms": 100.0,
        "rows": 100,
        "ops": [_stage(0, "MapRows", rows_in=100, rows_out=100, elapsed_ms=90.0)],
    }
    assert "per-row-map" not in _rules(profile)


def test_a_badly_starved_gpu_is_not_suppressed_by_the_size_floor():
    """The floor must be on the *pipeline's* time, not the GPU stage's.

    A starved GPU is by definition one that spends little time working, so gating on the GPU
    stage's own duration suppresses the finding precisely when the starvation is worst. This
    is the shape that was silently missed: 11x starved, GPU stage well under the floor."""
    profile = {
        "total_ms": 200.0,
        "rows": 3000,
        "ops": [
            _stage(0, "MapBatches", elapsed_ms=13.0, backend="gpu"),
            _stage(1, "MapBatches", elapsed_ms=145.0),
        ],
    }
    assert "gpu-starved" in _rules(profile)


def test_a_tiny_run_is_still_too_small_to_conclude_from():
    """The floor still has to do its job: a millisecond-scale run says nothing."""
    profile = {
        "total_ms": 20.0,
        "rows": 10,
        "ops": [
            _stage(0, "MapBatches", elapsed_ms=1.0, backend="gpu"),
            _stage(1, "MapBatches", elapsed_ms=11.0),
        ],
    }
    assert "gpu-starved" not in _rules(profile)


def test_a_small_container_on_a_busy_host_is_not_told_its_box_is_oversubscribed(monkeypatch):
    """`os.getloadavg()` counts runnable tasks across the whole machine and Linux publishes no
    per-cgroup equivalent, so the slice-relative `load_per_core` is 16.0 for a 4-core container
    on a *half-idle* 128-core host. This rule read that figure and told the user their box was
    sixteen times oversubscribed and to go find a quieter machine — about a machine that was
    50% idle, on the single most common deployment shape there is."""
    from batcher.observe.insights import resources

    monkeypatch.setattr(
        resources,
        "cpu_contention",
        lambda: {"load_per_core": 16.0, "host_load_per_core": 0.5},
    )
    assert resources.stolen_cpu(0.2, resources.cpu_contention(), {}) == []


def test_a_genuinely_oversubscribed_host_still_reports_it(monkeypatch):
    from batcher.observe.insights import resources

    contention = {"load_per_core": 64.0, "host_load_per_core": 2.0}
    monkeypatch.setattr(resources, "cpu_contention", lambda: contention)
    found = resources.stolen_cpu(0.2, contention, {})
    assert [i.rule for i in found] == ["cpu-contended"]
    # The slice-relative figure is far larger, so the evidence says plainly that most of the
    # competing work is not this process's — which is the actionable half of the finding.
    assert "not ours" in found[0].evidence


def test_a_cgroup_landing_after_import_is_reported(monkeypatch):
    """The control plane's probes memoize at first use; a Ray worker's CPU quota lands when the
    actor is *placed*, which is after `import batcher`. The engine detects its own hardware
    locally, the two figures were never compared, and nothing anywhere said the two planes were
    describing different machines — while fan-out, spill thresholds and per-task CPU shares
    were all sized against the larger one."""
    import batcher._internal.hardware as hw
    from batcher.observe.insights import resources

    monkeypatch.setattr(hw, "engine_hardware", lambda: {"logical_cores": 4})
    monkeypatch.setattr(hw, "available_cpu_count", lambda: 16)
    found = resources.stale_core_budget({}, [], 0.0)
    assert [i.rule for i in found] == ["core-budget-mismatch"]
    assert found[0].detail == {"control_plane_cores": 16, "engine_cores": 4}


def test_agreement_and_ordinary_rounding_are_not_reported(monkeypatch):
    """One core is ordinary rounding between a CFS quota and a thread count; a factor is a
    different machine."""
    import batcher._internal.hardware as hw
    from batcher.observe.insights import resources

    monkeypatch.setattr(hw, "engine_hardware", lambda: {"logical_cores": 16})
    monkeypatch.setattr(hw, "available_cpu_count", lambda: 16)
    assert resources.stale_core_budget({}, [], 0.0) == []
    monkeypatch.setattr(hw, "engine_hardware", lambda: {"logical_cores": 15})
    assert resources.stale_core_budget({}, [], 0.0) == []


def test_an_engine_that_cannot_report_is_a_shrug_not_agreement(monkeypatch):
    """An installed extension routinely lags the source tree, and an absent answer must not
    read as 'the two planes agree'."""
    import batcher._internal.hardware as hw
    from batcher.observe.insights import resources

    monkeypatch.setattr(hw, "engine_hardware", dict)
    monkeypatch.setattr(hw, "available_cpu_count", lambda: 64)
    assert resources.stale_core_budget({}, [], 0.0) == []


def test_the_terminal_renders_numbers_through_the_one_shared_vocabulary():
    """The console must not carry its own formatters, however small they look.

    It used to carry four — `_count`, `_dur`, `_pct`, `_bytes` — two of which were
    byte-identical copies of `observe.inference.measures`, and one of which claimed in its
    docstring to match the dashboard "exactly" while disagreeing with it on every duration
    below a millisecond. Four hand-written tests here checked four of those pairings by
    hand; `_internal.humanize` is now the single implementation and
    `tests/unit/test_humanize_ui_parity.py` holds it against the real `ui.js` over a shared
    vector table, which is both stronger and one thing to maintain instead of four.

    This test's job is only to stop a fifth copy appearing.
    """
    import inspect

    from batcher.observe.console import paint, reporter, state

    for module in (paint, reporter, state):
        source = inspect.getsource(module)
        for banned in ("1024", "1e9", "1e6", '"KiB"', "'KiB'"):
            assert banned not in source, (
                f"{module.__name__} formats a magnitude itself; "
                "use batcher._internal.humanize so the terminal and the dashboard agree"
            )
    assert "humanize" in inspect.getsource(paint)
