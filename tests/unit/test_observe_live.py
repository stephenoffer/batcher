"""What the dashboard says about work in progress, and the one control that reaches the engine."""

from __future__ import annotations

import json
import re
import socket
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
from batcher._internal.humanize.redaction import sql_without_secrets
from batcher.api.orchestration.phases import PHASE_LABELS
from batcher.api.terminal.reports import sql_text
from batcher.api.terminal.reports.sql_text import note_sql, sql_of
from batcher.config import Config, DistributedConfig, MetadataConfig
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


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Content-Type": "text/plain"},
        {"Host": "evil.example"},
    ],
)
def test_another_site_cannot_cancel(ui, monkeypatch, headers):
    url, store = ui
    asked = []
    monkeypatch.setattr(store, "cancel", asked.append)
    sent = {"Content-Type": "application/json", **headers}
    request = urllib.request.Request(f"{url}/api/run/cancel", b'{"run_id": "r"}', sent)
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=5)
    assert caught.value.code == 403
    assert asked == []


@pytest.mark.parametrize(
    "outer",
    [
        "POST /api/run/cancel HTTP/1.1\r\nContent-Type: text/plain\r\n",
        "POST /nowhere HTTP/1.1\r\nContent-Type: text/plain\r\n",
        "PUT /api/run/cancel HTTP/1.1\r\n",
        "GET /api/pulse HTTP/1.1\r\n",
        "OPTIONS /api/run/cancel HTTP/1.1\r\n",
    ],
)
def test_a_refused_requests_body_is_never_read_as_another_request(ui, monkeypatch, outer):
    """A page can send any body. Read as a request, its headers would say what the page likes."""
    url, store = ui
    asked = []
    monkeypatch.setattr(store, "cancel", asked.append)
    host = url.removeprefix("http://")
    payload = '{"run_id": "victim"}'
    inner = (
        f"POST /api/run/cancel HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n\r\n{payload}"
    )

    def send(text: str) -> bytes:
        name, port = host.split(":")
        with socket.create_connection((name, int(port)), timeout=5) as connection:
            connection.sendall(text.encode())
            connection.shutdown(socket.SHUT_WR)
            return b"".join(iter(lambda: connection.recv(65536), b""))

    head = f"Host: {host}\r\nOrigin: https://evil.example\r\nContent-Length: {len(inner)}\r\n\r\n"
    assert send(outer + head + inner).count(b"HTTP/1.1 ") == 1
    twice = head.replace("Content-Length", "Content-Length: 0\r\nContent-Length", 1)
    send(outer + twice + inner)
    assert asked == []
    send(inner)  # the same bytes sent as a request of their own do reach the store
    assert asked == ["victim"]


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


def test_a_table_made_from_a_query_does_not_carry_that_querys_sql():
    session = bt.Session()
    session.sql("-- totals\nCREATE TABLE z AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
    assert sql_of(session.table("z")._plan) == ("", False)
    # A comment in front does not hide a real query.
    assert sql_of(session.sql("/* x */ SELECT a + 1 AS b FROM z")._plan)[1] is True


def test_the_sql_of_a_plan_that_shares_its_parts_is_found_quickly(monkeypatch):
    class Node:
        def __init__(self, *inputs: Node) -> None:
            self.inputs = inputs

    monkeypatch.setattr(sql_text, "children", lambda node: list(node.inputs))
    bottom = top = Node()
    for _ in range(60):  # 2 ** 60 paths from the top to the bottom
        top = Node(top, top)
    assert sql_of(top) == ("", False)
    note_sql(bottom, "SELECT 1")
    assert sql_of(top) == ("SELECT 1", False)


_SECRETS = [
    "'https://user:hunter2@host/x'",
    "'https://user:p@hunter2@host/x'",
    "'https://user:p/hunter2@host/x'",
    "'https://user:p<hunter2@host/x'",
    "'https://user:p''hunter2@host/x'",
    "`https://user:hunter2@host/x`",
    "'https://host/x?sig=hunter2&a=b'",
    "'https://host/x#t=hunter2'",
    "'postgresql:host=h password=hunter2 user=u'",
    "SECRET 'hunter2'",
    "PASSWORD\n          'hunter2'",
    "PASSWORD 'it''s_hunter2'",
    "password E'hunter2'",
    "password := hunter2",
    "s3_key2_password=hunter2",
    "api_key => 'hunter2'",
    'PASSWORD: "hunter2"',
    "{'password': 'hunter2'}",
    "{'Authorization': 'Bearer hunter2'}",
    "private_key='hunter2'",
    "passphrase='hunter2'",
    "SECRET 'a\\'hunter2'",
    "$$ password hunter2 $$",
    "-- don't\n SECRET 'hunter2'",
    "# don't\n 'y' SECRET 'hunter2' # isn't\n",
    "/* a /* it's */ */ SECRET 'hunter2'",
    "/* password hunter2 */",
    "-- https://u:hunter2@h/x\n",
    "$$https://u:hunter2@h/x$$",
    "# https://u:hunter2@h/x\n",
    "E'it\\'s', 'https://u:hunter2@h'",
    "'host=h pass=hunter2'",
]


@pytest.mark.parametrize("text", _SECRETS)
def test_credentials_are_left_out_of_recorded_sql(text):
    clean = sql_without_secrets(f"SELECT a, {text}, b FROM t")
    assert "hunter2" not in clean
    assert clean.startswith("SELECT a, ")


@pytest.mark.parametrize(
    "text",
    [
        "SELECT 'a@b.c' AS mail, \"x y\" FROM t WHERE k = 'https://host/path' -- why's that",
        "SELECT 'it''s', a /* c */ FROM `p.d.t` WHERE a > 1",
    ],
)
def test_ordinary_sql_is_recorded_as_it_was_written(text):
    assert sql_without_secrets(text) == text


@pytest.mark.parametrize(
    "part", ["ab-", "a.a.", "://", "password ", "password", "a_", "token='", "x@", "/*", "'", "--"]
)
@pytest.mark.parametrize("start", ["", "token "])
def test_removing_credentials_takes_time_in_proportion_to_the_text(start, part):
    started = time.perf_counter()
    sql_without_secrets(start + part * 60_000)
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO z SELECT a FROM t",
        "WITH q AS (SELECT 1 AS a) INSERT INTO z SELECT a FROM t",
        "WITH q AS (SELECT 1 AS a) DELETE FROM z WHERE a = 7",
    ],
)
def test_a_table_that_was_written_to_does_not_carry_that_statement(statement, table):
    session = bt.Session()
    session.sql("CREATE TABLE z AS SELECT 7 AS a UNION ALL SELECT 8 AS a")
    session.sql(statement, t=table)
    assert sql_of(session.table("z")._plan) == ("", False)


def test_a_run_is_recorded_without_the_credentials_in_its_sql(ui, table):
    url, _ = ui
    bt.sql(
        "SELECT a FROM t WHERE 'https://u:p@hunter2@h/x' <> CAST(b AS VARCHAR)", t=table
    ).collect()
    long = "SELECT a FROM t -- " + "x " * 9_980 + "https://u:hunter2@h/x\n WHERE a > 1"
    bt.sql(long, t=table).collect()
    for row in _call(f"{url}/api/runs")["rows"]:
        sql = _call(f"{url}/api/query/{row['id']}")["sql"]["text"]
        assert "SELECT a FROM t" in sql
        assert "hunter2" not in sql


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
    config = Config().replace(
        distributed=DistributedConfig(
            shuffle_token="s3cret", runtime_env={"env_vars": {"DB": "s3cret"}, "pip": ["x"]}
        ),
        metadata=MetadataConfig(uri="postgresql://user:p<'a s3cret@db/meta"),
    )
    rows = {r["name"]: r for r in settings_list(config)}
    assert rows["distributed.shuffle_token"]["changed"] is True
    assert rows["metadata.uri"]["value"].endswith("@db/meta")
    assert "s3cret" not in json.dumps(list(rows.values()), default=str)
    assert rows["observability.ui_port"] == {
        "name": "observability.ui_port",
        "value": 4040,
        "default": 4040,
        "changed": False,
    }
    assert rows["distributed.runtime_env"]["value"]["pip"] == ["x"]
    assert set(rows) == set(bt.config.option_names())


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


def _saved_run() -> dict:
    lists = ("siblings", "sources", "columns", "decisions", "raised_at", "timeline", "explain")
    return {
        "query_id": "r",
        "status": "ok",
        "total_ms": 1.0,
        "n_done": 1,
        "summary": {"title": "x", "problems": []},
        **{name: [] for name in lists},
        "profile": {"ops": [{"op_id": 1, "rows_out": 2}]},
        "dag": {"nodes": [{"op_id": 1}], "edges": []},
    }


def test_a_saved_run_can_be_opened():
    assert Modules("run/share.js")(f"share.readable({json.dumps(_saved_run())})") is True


@pytest.mark.parametrize(
    "change",
    [
        {"n_done": "<a href=x>"},
        {"dag": {"nodes": [{"op_id": '1"><img src=x>'}], "edges": []}},
        {"dag": {"nodes": [{"op_id": ['1"><img src=x>']}], "edges": []}},
        {"dag": {"nodes": [], "edges": [{"from": ["<b>"], "to": 1}]}},
        {"profile": {"ops": [{"op_id": 1, "rows_out": "<b>"}]}},
        {"profile": {"ops": [{"op_id": 1, "rows_out": ["<b>"]}]}},
        {"profile": {"phases": [{"ms": 1}]}},
        {"sql": 7},
        {"output": "x"},
        {"status": "running"},
        {"decisions": [None]},
        {"columns": ["a"]},
        {"sources": [{}]},
        {"summary": []},
        {"total_ms": None},
        {"timeline": [None]},
        {"timeline": [{"at": 0, "ms": 1}]},
        {"explain": [{"depth": 1}]},
    ],
)
def test_a_file_that_could_inject_markup_or_break_the_page_is_refused(change):
    js = Modules("run/share.js")
    assert js(f"share.readable({json.dumps(_saved_run() | change)})") is False


@pytest.mark.parametrize("other", ["null", "[]", "{}", "7", '{"query_id": "r"}'])
def test_a_file_that_is_not_a_run_is_refused(other):
    assert Modules("run/share.js")(f"share.readable({other})") is False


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
