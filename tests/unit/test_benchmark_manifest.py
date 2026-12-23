"""A run record names the code, data and plans behind it, and a board cites it cell by cell.

`benchmarks/manifest.py` and `envinfo.source_identity` exist so a published ratio can be
traced to the run that produced it (review action EV05). These tests pin what each part
records: which code ran, including uncommitted changes and on a cluster with no ``.git``;
which data, by content; the plan Batcher chose, stored once; every registered case a run
left out; and a board whose every number links the one record it was computed from, with
a failed or skipped case kept in its denominator.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
if str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))

import manifest  # noqa: E402
import suites  # noqa: E402, F401  (import registers every benchmark)
from envinfo import short_source, source_identity  # noqa: E402
from harness import CompareResult, EngineResult, write_run_record  # noqa: E402
from registry import REGISTRY, Case  # noqa: E402
from sources.tables import TPCH_TABLES  # noqa: E402

pytestmark = pytest.mark.unit


def _repo(path: Path) -> Path:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)

    git("init", "-q")
    (path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "c")
    return path


def test_a_clean_tree_is_its_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BT_SOURCE_SHA", raising=False)
    source = source_identity(str(_repo(tmp_path)))
    assert len(source["sha"]) == 40
    assert source["dirty_digest"] is None
    assert short_source(source) == source["sha"][:8]


def test_the_digest_names_the_uncommitted_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BT_SOURCE_SHA", raising=False)
    repo = _repo(tmp_path)
    digests = []
    for content in ("x = 2\n", "x = 3\n"):
        (repo / "a.py").write_text(content)
        digests.append(source_identity(str(repo))["dirty_digest"])
    (repo / "b.py").write_text("y = 1\n")
    digests.append(source_identity(str(repo))["dirty_digest"])
    assert None not in digests
    assert len(set(digests)) == 3
    (repo / "b.py").unlink()
    (repo / "a.py").write_text("x = 2\n")
    again = source_identity(str(repo))
    assert again["dirty_digest"] == digests[0]
    assert short_source(again).endswith("-dirty")


def test_a_cluster_job_reads_the_source_it_was_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BT_SOURCE_SHA", raising=False)
    assert source_identity(str(tmp_path))["sha"] == "unknown"  # a staged copy has no .git
    monkeypatch.setenv("BT_SOURCE_SHA", "f" * 40)
    monkeypatch.setenv("BT_SOURCE_DIRTY_DIGEST", "")
    assert source_identity(str(tmp_path)) == {"sha": "f" * 40, "dirty_digest": None}


def test_a_file_backed_input_is_identified_by_its_content(tmp_path: Path) -> None:
    table_dir = tmp_path / TPCH_TABLES[0]
    table_dir.mkdir()
    path = table_dir / "part0.parquet"

    def identity(values: list[int]) -> dict:
        # No dictionary, statistics or compression: files that differ only in a value then
        # have byte-identical footers, so a footer hash would call them the same data.
        plain = {"use_dictionary": False, "write_statistics": False, "compression": "none"}
        pq.write_table(pa.table({"k": values}), path, **plain)
        tables = manifest.input_identity("tpch", 1, str(tmp_path))["tables"]
        [entry] = tables[TPCH_TABLES[0]]["files"]
        return entry

    first = identity([1, 2, 3])
    assert (first["rows"], first["row_groups"]) == (3, 1)
    assert identity([1, 5, 3])["sha256"] != first["sha256"]
    assert identity([1, 2, 3])["sha256"] == first["sha256"]


def test_inputs_nothing_hashed_say_why() -> None:
    assert manifest.input_identity("h2o-join", 1, None)["kind"] == "generated"
    remote = manifest.input_identity("tpch", 1, "s3://bucket/tpch")["tables"]
    assert all(t["files"] is None and t["reason"] for t in remote.values())


def test_a_registered_case_a_run_left_out_is_named() -> None:
    registered = [c.name for c in REGISTRY.select(dataset="tpch")]
    ran = CompareResult(name=registered[0])
    args = Namespace(scale=1, source="s3://bucket/tpch")
    built = manifest.build_manifest(["tpch"], args, [[ran]], wall_s=2.5)
    tpch = built["datasets"]["tpch"]
    assert tpch["registered"] == registered
    assert tpch["not_run"] == registered[1:]
    assert built["wall_s"] == 2.5


class _Runner:
    def __init__(self, plan: str | Exception) -> None:
        self._plan = plan

    def __call__(self, query: str) -> pa.Table:
        raise AssertionError("record_plans must not run the query")

    def plan(self, query: str) -> str:
        if isinstance(self._plan, Exception):
            raise self._plan
        return f"{self._plan}: {query}"


def _ran(*engines: str) -> CompareResult:
    return CompareResult(name="c", engines={e: EngineResult(ms=1.0) for e in engines})


def test_the_chosen_plan_is_recorded_for_the_engine_that_can_say() -> None:
    result = _ran("batcher", "duckdb")
    ctx = SimpleNamespace(sql_runners=lambda: {"batcher": _Runner("P"), "duckdb": len})
    case = Case(family="f", name="c", dataset="d", build=dict, sql="SELECT 1")
    manifest.record_plans(result, case, ctx)
    assert result.engines["batcher"].plan == "P: SELECT 1"
    assert result.engines["duckdb"].plan is None

    failing = _ran("batcher")
    ctx = SimpleNamespace(sql_runners=lambda: {"batcher": _Runner(RuntimeError("boom"))})
    manifest.record_plans(failing, case, ctx)
    assert failing.engines["batcher"].plan == "unavailable: RuntimeError: boom"

    native = _ran("batcher")
    manifest.record_plans(native, Case(family="f", name="c", dataset="d", build=dict), ctx)
    assert native.engines["batcher"].plan is None


def test_the_run_record_stores_each_plan_once(tmp_path: Path) -> None:
    def run() -> list[CompareResult]:
        result = _ran("batcher")
        result.engines["batcher"].plan = "P"
        return [result]

    path = tmp_path / "record.json"
    write_run_record(
        path, fingerprint={}, args={}, runs=[run(), run()], summaries=[[], []], manifest={}
    )
    record = json.loads(path.read_text())
    key = hashlib.sha256(b"P").hexdigest()
    assert record["manifest"]["plans"] == {key: "P"}
    assert [r[0]["engines"]["batcher"]["plan"] for r in record["runs"]] == [key, key]


def _summary(engine: str, value: float, wins: int, excluded: dict | None = None) -> dict:
    """A summary as a paired-rounds record holds it: `value` is best-of-N, beside the median."""
    return {
        "engine": engine,
        "value": value - 0.05,
        "median_value": value,
        "interval": [value - 0.1, value + 0.1],
        "wins": wins,
        "excluded": excluded or {},
        "worst": ["q7", 2.5],
    }


def _record(path: Path, summaries: list[list[dict]], cases: int, not_run: list[str]) -> str:
    record = {
        "fingerprint": {"git_sha": "abcd1234"},
        "args": {"benchmark": "tpcds", "scale": 10, "scan": False},
        "manifest": {"datasets": {"tpcds": {"registered": [], "not_run": not_run}}},
        "runs": [[{"name": f"q{i}"} for i in range(cases)] for _ in summaries],
        "summaries": summaries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return str(path)


def _cells(board: str) -> list[str]:
    return [cell.strip() for cell in board.splitlines()[2].strip("|").split("|")]


def test_every_board_cell_links_the_record_it_came_from(tmp_path: Path) -> None:
    summaries = [[_summary("duckdb", 0.8, 3, {"FAILED": 1}), _summary("polars", 0.5, 4)]]
    path = _record(tmp_path / "results" / "a.json", summaries, cases=5, not_run=["q9"])
    cells = _cells(manifest.render_board([path], str(tmp_path)))
    link = "(results/a.json)"
    assert cells == [
        "tpcds 10",
        f"[0.800 [0.700, 0.900]]{link}",
        f"[0.500 [0.400, 0.600]]{link}",
        f"[3 of 5]{link}",  # the FAILED case stays in the denominator
        f"[q7 2.50x]{link}",
        f"[1 FAILED, 1 not run]{link}",
        f"[abcd1234]{link}",
    ]


def test_a_repeated_run_reports_its_median_repeat(tmp_path: Path) -> None:
    summaries = [[_summary("duckdb", v, w)] for v, w in ((0.9, 1), (0.7, 3), (0.8, 2))]
    path = _record(tmp_path / "r.json", summaries, cases=4, not_run=[])
    cells = _cells(manifest.render_board([path], str(tmp_path)))
    assert cells[1] == "[0.800 [0.700, 0.900], median of 3](r.json)"
    assert cells[3] == "[2 of 4](r.json)"


def test_a_record_from_before_paired_rounds_says_it_is_best_of_n(tmp_path: Path) -> None:
    older = {"engine": "duckdb", "value": 0.8, "wins": 3, "excluded": {}, "worst": None}
    path = _record(tmp_path / "old.json", [[older]], cases=4, not_run=[])
    cell = _cells(manifest.render_board([path], str(tmp_path)))[1]
    assert cell == "[0.800 (best-of-N)](old.json)"
