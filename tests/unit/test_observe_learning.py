"""What the dashboard says the optimizer has learned, held against the store it learned it in."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import urllib.request

import pytest
from dashboard_js import Modules

import batcher as bt
from batcher._internal.concurrency.providers import ask
from batcher._internal.humanize.redaction import relation_name
from batcher.api.tuning.report import learned_entries, learning_report
from batcher.config import Config, MetadataConfig, config_context
from batcher.core.runtime import default_hub, reset_default_hub
from batcher.kyber.signature import plan_signature
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend
from batcher.metadata.backends.layered import LayeredBackend
from batcher.observe.pipelines import PipelineRegistry
from batcher.observe.server import UIServer
from batcher.observe.store import ActivityStore
from batcher.plan.feedback import OperatorFeedback

pytestmark = pytest.mark.unit

col = bt.col


@pytest.fixture(autouse=True)
def fresh_store():
    """Each test learns from nothing, and leaves nothing for the next."""
    reset_default_hub()
    yield
    reset_default_hub()


@pytest.fixture
def ui(tmp_path):
    store = ActivityStore(registry=PipelineRegistry(tmp_path / "p.json"))
    server = UIServer(store, port=0)
    server.start()
    yield server.url, store
    server.stop()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read())


@pytest.fixture
def tables(tmp_path):
    rows = 5000
    data = {"id": list(range(rows)), "k": [i % 50 for i in range(rows)], "s": ["zebra"] * rows}
    bt.from_pydict(data).write.parquet(str(tmp_path / "orders"))
    bt.from_pydict({"k": list(range(50)), "g": [i % 3 for i in range(50)]}).write.parquet(
        str(tmp_path / "groups")
    )
    return bt.read.parquet(str(tmp_path / "orders")), bt.read.parquet(str(tmp_path / "groups"))


def _joined(tables):
    orders, groups = tables
    return orders.filter(col("id") > 10).join(groups, on="k").group_by("g").agg(n=col("id").count())


def test_the_page_names_the_runs_and_pipelines_it_is_about(ui, tables):
    url, store = ui
    query = _joined(tables)
    for _ in range(4):
        query.collect()
    report = _get(f"{url}/api/learning")
    pipeline = plan_signature(query._plan)
    (shape,) = [s for s in report["shapes"] if s["signature"] == pipeline]
    assert (shape["rows"], shape["pipeline"]) == (3.0, pipeline)
    assert shape["title"] == store.catalog.pipeline(pipeline).title
    runs = {r["id"] for r in _get(f"{url}/api/runs")["rows"]}
    linked = [s for s in report["estimates"]["shapes"] if s["run"]]
    assert linked
    for step in linked:
        assert step["run"] in runs
        ops = _get(f"{url}/api/query/{step['run']}")["profile"]["ops"]
        assert ops[step["op"]]["kind"] == step["kind"]
    (join,) = report["joins"]
    assert join["run"] in runs
    assert [a["name"] for a in join["arms"]] == ["broadcast"]


def test_tables_and_columns_are_listed_with_what_is_known(tables):
    _joined(tables).collect()
    report = learning_report()
    orders = next(t for t in report["tables"] if t["name"].endswith("/orders"))
    assert (orders["format"], orders["rows"]) == ("parquet", 5000)
    known = {c["name"]: c for c in orders["columns"]}
    assert known["k"]["distinct"] == pytest.approx(50, rel=0.1)


def _judged(expected: float, actual: int, signature: str = "shape") -> OperatorFeedback:
    return OperatorFeedback(
        op_id=3,
        kind="filter",
        n_actual=actual,
        t_op_ms=1.0,
        m_peak_bytes=0,
        selectivity=1.0,
        batch_size=1,
        n_estimated=expected,
        signature=signature,
    )


def test_estimates_are_judged_the_same_in_both_directions():
    hub = default_hub()
    for expected, actual in ((100, 100), (100, 199), (100, 5), (100, 2000), (0, 7)):
        hub.record(_judged(expected, actual, f"s{expected}-{actual}"))
    found = learning_report()["estimates"]
    assert (found["judged"], found["close"], found["far"]) == (4, 2, 2)  # 0 means not estimated
    assert [round(s["miss"], 1) for s in found["shapes"]] == [20.0, 20.0, 2.0, 1.0]


def test_a_shape_shows_how_its_first_and_last_estimates_did():
    hub = default_hub()
    for expected in (10, 100, 1000):
        hub.record(_judged(expected, 1000))
    (shape,) = learning_report()["estimates"]["shapes"]
    assert (shape["seen"], shape["first_miss"], shape["miss"]) == (3, 100.0, 1.0)


def test_values_from_the_data_are_left_out_unless_asked_for():
    hub = default_hub()
    column = {"min": "aardvark", "max": "zebra", "ndv": 2, "mcv": {"zebra": 0.9}}
    hub.save_params("io.source_stats:parquet:/orders", {"row_count": 9, "columns": {"s": column}})
    hub.put_keyed_param("tuning.topn_kth", "x", "zebra")
    hub.put_keyed_param("dist.skew", "x", {"heavy": ["zebra"]})
    hub.put_keyed_param("a.family.nobody.described", "x", "zebra")
    hub.put_keyed_param("kyber.stats", "__column_mcv__", {"id:parquet:/o\x1fs": {"zebra": 1}})
    report = learning_report()
    families = [f["name"] for f in report["families"]]
    everything = [report, *(learned_entries(name) for name in families)]
    assert "zebra" not in json.dumps(everything)
    assert "aardvark" not in json.dumps(everything)
    (known,) = next(t for t in report["tables"] if t["name"] == "/orders")["columns"]
    assert (known["distinct"], known["range"], known["common"]) == (2, True, 1)
    shown = [learning_report(True), learned_entries("tuning.topn_kth", True)]
    assert json.dumps(shown).count("zebra") >= 2


def test_credentials_in_a_tables_address_are_left_out():
    default_hub().save_params("io.source_stats:csv:https://me:pw@h/x.csv?sig=abc", {"row_count": 1})
    text = json.dumps([learning_report(), learned_entries("io.source_stats", True)])
    assert "h/x.csv" in text
    assert "me:pw" not in text
    assert "sig=abc" not in text


def test_reading_the_report_never_switches_the_process_to_another_store(tmp_path):
    """A web request is served on a thread that has the default config, not the query's."""
    durable = Config().replace(
        metadata=MetadataConfig(backend="sqlite", uri=str(tmp_path / "m.db"))
    )
    with config_context(durable):
        hub = default_hub()
        hub.record(_judged(10, 10))
    found = []
    reader = threading.Thread(target=lambda: found.append(learning_report()))
    reader.start()
    reader.join()
    assert found[0]["store"]["durable"] is True
    assert found[0]["totals"]["measured"] == 1
    with config_context(durable):
        assert default_hub() is hub


def test_the_correction_shown_is_the_one_the_optimizer_applies():
    from batcher.kyber.learning import measured_corrections

    hub = default_hub()
    for run in range(12):
        hub.record(_judged(100, 300 + run, "a"))
        hub.record(_judged(100, 0 if run % 2 else 40, "b"))
    hub.record(_judged(100, 900, "seldom"))
    shown = {s["signature"]: s["correction"] for s in learning_report()["estimates"]["shapes"]}
    applied = measured_corrections(hub)
    assert shown["a"] == pytest.approx(applied["a"])
    assert shown["b"] == pytest.approx(applied["b"])
    assert shown["seldom"] is None


def test_reading_the_report_leaves_the_optimizers_own_state_alone(monkeypatch):
    """That state has no lock, so a second thread in it can make a running query fail."""
    import batcher.kyber.learning as learning

    default_hub().record(_judged(10, 10))
    touched = []
    for name in ("measured_corrections", "_q_error_samples", "_cardinality_corrections"):
        monkeypatch.setattr(learning, name, lambda *_a, name=name: touched.append(name))
    assert learning_report()["totals"]["measured"] == 1
    assert touched == []


def test_a_source_read_by_a_query_is_not_named_after_the_values_in_it():
    query = "sqlite3:9f2c:SELECT * FROM t WHERE ssn='123-45' AND 'password=x'<>'https://x/y'"
    hub = default_hub()
    hub.save_params(
        f"io.source_stats:dbapi:{query}", {"row_count": 3, "columns": {"a": {"ndv": 1}}}
    )
    hub.save_params("io.source_stats:iceberg:db.t|ssn = '123-45'", {"row_count": 2})
    hub.put_keyed_param("kyber.stats", "__column_ndv__", {f"id:dbapi:{query}\x1fa": 3.0})
    hub.put_keyed_param("udf_scan_tput", f"dbapi:{query}", {"rate": 1.0})
    found = [
        learning_report(),
        *(learned_entries(f["name"]) for f in learning_report()["families"]),
    ]
    assert "123-45" not in json.dumps(found)
    names = [t["name"] for t in found[0]["tables"]]
    assert len(set(names)) == 2
    assert all(name.startswith("source ") for name in names)


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("s3://bucket/orders@v5", "s3://bucket/orders@v5"),
        ("/data/my orders/2026", "/data/my orders/2026"),
        ("db.schema.table", "db.schema.table"),
        ("https://me:pw@host/x.csv", "https://<redacted>@host/x.csv"),
        ("https://me:p/w@host", "https://<redacted>@host"),
        ("s3://b/x?sig=abc", "s3://b/x?<redacted>"),
    ],
)
def test_an_ordinary_table_keeps_its_name(name, shown):
    assert relation_name(name) == shown


def test_a_run_over_a_query_source_does_not_record_the_query(tmp_path, ui):
    path = tmp_path / "x.db"
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE t (a INTEGER, ssn TEXT)")
        db.execute("INSERT INTO t VALUES (1, '123-45')")
        db.commit()
    rows = bt.read.sql("SELECT a FROM t WHERE ssn = '123-45'", uri=f"sqlite:///{path}")
    assert rows.group_by("a").agg(n=col("a").count()).collect().num_rows == 1
    (run,) = _get(f"{ui[0]}/api/runs")["rows"]
    document = _get(f"{ui[0]}/api/query/{run['id']}")
    assert "123-45" not in json.dumps([document["sources"], run, _get(f"{ui[0]}/api/learning")])


def test_a_scan_for_the_page_does_not_undo_an_update_made_during_it():
    shared = InProcessBackend()
    layered = LayeredBackend(shared)
    hub = MetadataHub(layered)
    hub.put_keyed_param("n", "a", 1)
    hub.put_keyed_param("n", "b", 1)
    scan = shared.scan

    def interrupted(table, prefix=()):
        for i, item in enumerate(list(scan(table, prefix))):
            if i == 0:
                hub.put_keyed_param("n", "a", 2)
            yield item

    shared.scan = interrupted
    hub.learned_params()
    assert json.loads(layered.get("learned_params", ("n", "a"))) == 2


def test_a_query_that_ends_in_a_filter_is_known(ui, tables):
    query = tables[0].filter(col("k") == 3)
    for _ in range(2):
        query.collect()
    report = _get(f"{ui[0]}/api/learning")
    (shape,) = [s for s in report["shapes"] if s["signature"] == plan_signature(query._plan)]
    assert shape["rows"] == 100


def test_times_from_another_machine_are_not_mixed_in():
    hub = default_hub()
    from batcher.metadata.hardware_scope import scoped
    from batcher.metadata.outcome_context import outcome_keys

    key = outcome_keys("j")[-1]
    hub.put_keyed_param("tuning.join_cold_v1", "j", 1)
    hub.put_keyed_param("tuning.join_arm_v3@another", key, {"hash": {"n": 3, "mean": 1.0}})
    assert learning_report()["joins"] == []
    here = {"hash": {"n": 3, "mean": 9.0}, "broadcast": {"n": 3, "mean": 5.0}}
    hub.put_keyed_param(scoped("tuning.join_arm_v3"), key, here)
    (join,) = learning_report()["joins"]
    assert [(a["name"], a["mean"]) for a in join["arms"]] == [("broadcast", 5.0), ("hash", 9.0)]


def test_every_learned_entry_is_listed_whichever_shape_it_was_written_in():
    hub = MetadataHub(InProcessBackend())
    hub.save_params("old", {"a": 1, "b": 2})
    hub.put_keyed_param("old", "b", 3)
    hub.put_keyed_param("new", "c", {"d": 4})
    assert hub.learned_params() == {"old": {"a": 1, "b": 3}, "new": {"c": {"d": 4}}}


def test_before_any_query_there_is_nothing_to_show(ui, monkeypatch):
    monkeypatch.setattr("batcher._internal.concurrency.providers._answers", {})
    assert ask("learning") is None
    assert _get(f"{ui[0]}/api/learning") == {"empty": True}
    assert _get(f"{ui[0]}/api/learning/entries?family=x") == {"entries": []}


def test_the_page_says_how_far_off_an_estimate_was():
    js = Modules("pages/learning.js")
    assert js("learning.factor(1.02)") == "on target"
    assert js("learning.factor(3.14)") == "3.1x off"
    assert js("learning.factor(25000)") == "25.0Kx off"


def test_every_strategy_that_can_win_has_a_name_on_the_page():
    from batcher.kyber.learned_tuning import JOIN_ARMS

    assert set(JOIN_ARMS) | {"one_shot", "staged"} == set(
        Modules("pages/learning.js")("learning.ARMS")
    )
