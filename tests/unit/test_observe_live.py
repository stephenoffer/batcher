"""What the dashboard says about work in progress, and the one control that reaches the engine."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from itertools import pairwise
from pathlib import Path

import pytest
from dashboard_js import Modules

import batcher as bt
from batcher._internal import events
from batcher._internal.errors import QueryCancelledError
from batcher.api.orchestration.phases import PHASE_LABELS
from batcher.api.terminal.reports.sql_text import sql_of
from batcher.config import Config, DistributedConfig
from batcher.observe.catalog.summary import ended_as
from batcher.observe.live import ResourceHistory, StreamHistory, thread_stacks
from batcher.observe.pipelines import PipelineRegistry
from batcher.observe.server import UIServer
from batcher.observe.server.handler import Handler
from batcher.observe.store import ActivityStore
from batcher.observe.system import settings_list

pytestmark = pytest.mark.unit


@pytest.fixture
def ui(tmp_path):
    store = ActivityStore(registry=PipelineRegistry(tmp_path / "p.json"))
    server = UIServer(store, port=0)
    server.start()
    yield server.url, store
    server.stop()


def _call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def _refusal(url, body):
    with pytest.raises(urllib.error.HTTPError) as caught:
        _call(url, body)
    return caught.value.code


class _Slow:
    """A query that runs until it is told to stop, on its own thread."""

    def __init__(self) -> None:
        self.raised: BaseException | None = None
        self.begun = threading.Event()
        self._thread = threading.Thread(target=self._run)

    def _step(self, batch):
        self.begun.set()
        time.sleep(0.05)
        return batch

    def _run(self) -> None:
        rows = bt.from_pydict({"a": list(range(20_000))})
        try:
            rows.map_batches(self._step, batch_size=5).collect()
        except Exception as exc:
            self.raised = exc

    def __enter__(self):
        self._thread.start()
        assert self.begun.wait(20)
        return self

    def join(self) -> None:
        self._thread.join(20)
        assert not self._thread.is_alive()

    def __exit__(self, *_exc) -> None:
        for query_id in bt.running_queries():
            bt.cancel_query(query_id)
        self.join()


# --- cancelling ---------------------------------------------------------------------------------


def test_cancelling_from_the_dashboard_stops_the_query_and_is_not_a_failure(ui):
    url, _ = ui
    with _Slow() as query:
        (run,) = _call(f"{url}/api/runs?q=status:running")["rows"]
        assert _call(f"{url}/api/query/{run['id']}")["cancellable"] is True
        assert _call(f"{url}/api/run/cancel", {"run_id": run["id"]}) == {"cancelled": True}
        query.join()
    assert isinstance(query.raised, QueryCancelledError)
    (row,) = _call(f"{url}/api/runs?q=status:cancelled")["rows"]
    assert row["id"] == run["id"]
    assert row["problems"] == []
    assert _call(f"{url}/api/home")["n_needs"] == 0
    assert _call(f"{url}/api/query/{run['id']}")["cancellable"] is False
    assert _call(f"{url}/api/run/cancel", {"run_id": run["id"]}) == {"cancelled": False}


def test_a_dashboard_open_to_the_network_cannot_cancel(ui, monkeypatch):
    url, store = ui
    monkeypatch.setattr("batcher.observe.server.handler._LOOPBACK_NAMES", frozenset())
    monkeypatch.setattr(Handler, "_host_allowed", lambda self: True)
    asked = []
    monkeypatch.setattr(store, "cancel", asked.append)
    assert _refusal(f"{url}/api/run/cancel", {"run_id": "r"}) == 403
    assert asked == []


@pytest.mark.parametrize("body", [{}, {"run_id": 7}, ["r"]])
def test_a_malformed_cancel_is_refused(ui, body):
    assert _refusal(f"{ui[0]}/api/run/cancel", body) == 400


def test_cancelling_an_unknown_run_does_nothing(ui):
    assert _call(f"{ui[0]}/api/run/cancel", {"run_id": "nope"}) == {"cancelled": False}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        ("QueryCancelledError: query q-1 was cancelled", "cancelled"),
        ("KeyboardInterrupt: ", "cancelled"),
        (
            "QueryCancelledError: query q-1 exceeded execution.query_timeout_s=1s during "
            "core.execute and was cancelled",
            "failed",
        ),
        ("ValueError: the order was cancelled", "failed"),
    ],
)
def test_only_a_run_somebody_stopped_is_cancelled(error, status):
    assert ended_as(error) == status


# --- the SQL a run was written as -----------------------------------------------------------------


@pytest.fixture
def table():
    return bt.from_pydict({"a": [1, 2, 3], "b": [1, 1, 2]})


def test_a_run_shows_its_sql_and_whether_that_is_all_of_it(ui, table):
    url, _ = ui
    text = "SELECT b, SUM(a) AS s FROM t GROUP BY b"
    bt.sql(text, t=table).collect()
    bt.sql(text, t=table).sort("s").collect()
    table.group_by("b").agg(m=bt.col("a").max()).collect()
    rows = _call(f"{url}/api/runs")["rows"]
    found = [_call(f"{url}/api/query/{r['id']}")["sql"] for r in rows]
    assert found == [None, {"text": text, "whole": False}, {"text": text, "whole": True}]
    assert _call(f"{url}/api/runs?q=%22sum(a)%20as%20s%22")["matched"] == 2


def test_a_shared_table_is_never_labelled_with_one_querys_sql(table):
    bt.sql("SELECT * FROM t", t=table)
    assert sql_of(table._plan) == ("", False)


def test_credentials_in_a_url_are_left_out_of_the_recorded_sql(table):
    query = "SELECT a FROM t WHERE 'https://user:pw@host/x?sig=SECRET' <> CAST(a AS VARCHAR)"
    text, _ = sql_of(bt.sql(query, t=table)._plan)
    assert "https://host/x?..." in text
    assert "pw" not in text
    assert "SECRET" not in text


# --- the timeline ---------------------------------------------------------------------------------


def test_the_phases_of_a_run_follow_each_other_to_its_end(ui, table):
    url, _ = ui
    table.sort("a").collect()
    (row,) = _call(f"{url}/api/runs")["rows"]
    run = _call(f"{url}/api/query/{row['id']}")
    spans = run["timeline"]
    assert {"optimizing", "executing"} <= {s["label"] for s in spans}
    for before, after in pairwise(spans):
        assert before["at"] + before["ms"] == pytest.approx(after["at"])
    assert spans[-1]["at"] + spans[-1]["ms"] == pytest.approx(run["total_ms"])


def test_every_phase_has_a_label_a_person_can_read():
    package = Path(bt.__file__).parent
    begun = {
        name
        for path in (package / "api").rglob("*.py")
        for name in re.findall(r"phases\.begin\(\"([\w.]+)\"\)", path.read_text())
    }
    assert "core.execute" in begun
    assert begun <= set(PHASE_LABELS)


def test_partition_finish_times_are_counted_from_the_start_of_the_run(ui):
    url, _ = ui
    with events.query_scope("20261227-000000-1-000001"):
        events.publish(events.QUERY_START, query_id="20261227-000000-1-000001", name="sort")
        for slot in range(3):
            events.publish(events.PARTITION, name="sort", total=4, slot=slot)
    run = _call(f"{url}/api/query/20261227-000000-1-000001")
    stage = run["live"]["partitions"]["stages"]["sort"]
    assert (stage["done"], stage["total"]) == (3, 4)
    assert len(stage["finished"]) == 3
    assert all(0 <= at < 60_000 for at in stage["finished"])
    assert stage["finished"] == sorted(stage["finished"])


# --- streams, resources, settings and threads -----------------------------------------------------


def _batch(name: str, i: int, **fields) -> events.Event:
    made = {"batch_id": i, "input_rows": 10, "duration_ms": 5.0, "duration_read_ms": 2.0}
    return events.Event(events.STREAM, ts=i, wall=1000.0 + i, name=name, fields=made | fields)


def test_streams_keep_their_totals_when_old_batches_are_dropped():
    history = StreamHistory()
    for i in range(1000):
        history.handle(_batch("clicks", i))
    (stream,) = history.snapshot()
    assert (stream["batches"], stream["input"]) == (1000, 10_000)
    assert len(stream["recent"]) < 1000
    assert stream["recent"][-1]["batch_id"] == 999
    assert stream["recent"][-1]["phases"] == {"read": 2.0}


def test_a_process_that_names_every_stream_differently_stays_bounded():
    history = StreamHistory()
    for i in range(500):
        history.handle(_batch(f"s{i}", i))
    assert len(history) < 100
    assert history.snapshot()[0]["name"] == "s499"


def test_resource_readings_are_plausible():
    pytest.importorskip("psutil")
    history = ResourceHistory()
    assert history.sample()
    until = time.monotonic() + 0.05
    while time.monotonic() < until:
        pass
    assert history.sample()
    taken = history.snapshot()
    (reading,) = taken["samples"]
    assert reading["cores"] > 0
    assert reading["memory"] > 1_000_000
    assert taken["cores"] >= 1


def test_settings_say_what_was_changed_and_hide_secrets():
    config = Config().replace(distributed=DistributedConfig(shuffle_token="s3cret"))
    rows = {r["name"]: r for r in settings_list(config)}
    assert rows["distributed.shuffle_token"]["changed"] is True
    assert "s3cret" not in json.dumps(list(rows.values()), default=str)
    assert rows["observability.ui_port"] == {
        "name": "observability.ui_port",
        "value": 4040,
        "default": 4040,
        "changed": False,
    }
    assert set(rows) <= set(bt.config.option_names()) | {
        n for n in rows if isinstance(rows[n]["value"], (list, dict))
    }


def test_a_thread_shows_where_it_is_and_never_its_source_text():
    ready, done = threading.Event(), threading.Event()

    def wait_with_a_secret() -> None:
        password = "hunter2"
        ready.set()
        done.wait(10)
        del password

    thread = threading.Thread(target=wait_with_a_secret, name="stuck")
    thread.start()
    ready.wait(10)
    try:
        stacks = {t["name"]: t["stack"] for t in thread_stacks()}
    finally:
        done.set()
        thread.join()
    assert any("in wait_with_a_secret" in frame for frame in stacks["stuck"])
    assert "hunter2" not in json.dumps(stacks)


# --- what the page makes of it --------------------------------------------------------------------


def test_a_straggling_partition_is_pointed_out():
    js = Modules("run/timeline.js")
    even = list(range(100, 120))
    assert js(f"timeline.finishes({even}).late") is False
    assert js(f"timeline.finishes({[*even, 900]}).late") is True
    assert js("timeline.finishes([5, 900]).late") is False  # too few to call one of them late


def test_repeated_phases_share_a_lane():
    js = Modules("run/timeline.js")
    spans = "[{label: 'a', at: 0, ms: 1}, {label: 'b', at: 1, ms: 2}, {label: 'a', at: 3, ms: 4}]"
    lanes = js(f"timeline.lanes({spans})")
    assert [(lane["label"], len(lane["spans"]), lane["total"]) for lane in lanes] == [
        ("a", 2, 5),
        ("b", 1, 2),
    ]


def test_progress_prefers_partitions_and_never_claims_to_be_finished():
    js = Modules("run/progress.js")
    parts = "{live: {partitions: {done: 3, total: 4}}}"
    assert js(f"progress.fraction({parts}, 100, 50).at") == 0.75
    assert js("progress.fraction({}, 100, 50).at") == 0.5
    late = js("progress.fraction({}, 100, 5000)")
    assert late["at"] < 1
    assert "longer than usual" in late["from"]
    assert js("progress.fraction({}, null, 50).at") is None


def test_a_file_that_is_not_a_run_or_could_inject_markup_is_refused():
    js = Modules("run/share.js")
    run = {
        "query_id": "r",
        "status": "ok",
        "summary": {"title": "x"},
        **{k: [] for k in ("siblings", "sources", "columns", "decisions", "raised_at")},
        "dag": {"nodes": [{"op_id": 1}], "edges": []},
    }
    assert js(f"share.readable({json.dumps(run)})") is True
    run["dag"]["nodes"][0]["op_id"] = '1"><img src=x>'
    assert js(f"share.readable({json.dumps(run)})") is False
    for other in ("null", "[]", "{}", '{"query_id": "r"}'):
        assert js(f"share.readable({other})") is False


def test_a_stream_is_behind_quiet_or_keeping_up():
    js = Modules("pages/streams.js")
    batch = "{{wall: 1000, duration_ms: 500, behind_by_ms: {}}}"
    assert js(f"streams.health({batch.format(0)}, 1001)[0]") == "ok"
    assert js(f"streams.health({batch.format(90)}, 1001)[0]") == "late"
    assert js(f"streams.health({batch.format(90)}, 5000)[0]") == "idle"


def test_the_plan_as_text_draws_its_branches():
    js = Modules("plan/text.js")
    rows = [
        {"depth": 0, "last": True, "ancestors": [], "kind": "hash_join", "detail": "on id"},
        {"depth": 1, "last": False, "ancestors": [False], "kind": "filter", "detail": "a > 1"},
        {"depth": 2, "last": True, "ancestors": [False, True], "kind": "scan", "detail": "x"},
        {"depth": 1, "last": True, "ancestors": [False], "kind": "scan", "detail": "y"},
    ]
    assert js(f"text.planText({json.dumps(rows)}, [])").split("\n") == [
        "Join on id",
        "├─ Filter a > 1",
        "│  └─ Read x",
        "└─ Read y",
    ]
