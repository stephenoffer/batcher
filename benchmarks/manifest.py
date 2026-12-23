"""What a run record needs beyond its timings to be reproduced, and the board drawn from it.

A board typed by hand into ``BENCHMARK_RESULTS.md`` cannot say which run a number came
from, so a reader cannot check it, and a case that failed or never ran drops out of its
denominator without a trace. ``run.py --json-out`` writes a run record (``write_run_record``)
holding every case's samples, checks and errors, and the machine and package fingerprint,
including the source identity (``envinfo.source_identity``). This module adds the rest:

* ``inputs``: which data each dataset read. File-backed suites record each parquet file's
  SHA-256 with its row count, row groups and codec. Generated suites name their fixed-seed
  generator, which the source identity pins.
* ``registered`` and ``not_run``: every case the dataset has, so a case left out of a run
  is visible beside one that ran and failed.
* the plan Batcher chose for each SQL case (``record_plans``), stored once per distinct plan.
* ``wall_s`` and ``shape``: what the run cost, as time on a named cluster shape.

``python benchmarks/manifest.py board <record.json>...`` prints a board with one row per
record, every cell a link to the record it was computed from.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import statistics
import sys
from typing import Any

import pyarrow.parquet as pq

from context import CORPUS_BENCHMARKS, SOURCE_FOR
from registry import REGISTRY, Case
from sources.tables import table_uris

#: Datasets built by a fixed-seed generator rather than read from files.
GENERATED = {
    "json": "datagen.build_events",
    "h2o-groupby": "datagen.build_groupby",
    "h2o-join": "datagen.build_join",
}


def record_plans(result: Any, case: Case, ctx: Any) -> None:
    """Attach to `result` the plan each engine whose runner can say chose for `case`.

    Called once `compare` has finished timing the case, so asking adds nothing to a sample.
    Only Batcher's runner answers today; a runner without ``plan`` is left alone.
    """
    if case.sql is None:
        return
    for name, runner in ctx.sql_runners().items():
        engine = result.engines.get(name)
        if not hasattr(runner, "plan") or engine is None or engine.error is not None:
            continue
        try:
            engine.plan = runner.plan(case.sql)
        except Exception as exc:  # a plan that cannot be rendered is recorded, not fatal
            engine.plan = f"unavailable: {type(exc).__name__}: {exc}"


def build_manifest(
    datasets: list[str], args: argparse.Namespace, runs: list[list[Any]], wall_s: float
) -> dict[str, Any]:
    """The manifest block of a run record: per-dataset inputs and coverage, and its cost."""
    ran = {r.name for run in runs for r in run}
    out: dict[str, Any] = {}
    for dataset in datasets:
        registered = [c.name for c in REGISTRY.select(dataset=dataset)]
        out[dataset] = {
            "registered": registered,
            "not_run": [name for name in registered if name not in ran],
            "inputs": input_identity(dataset, args.scale, args.source),
        }
    return {"datasets": out, "wall_s": round(wall_s, 3), "shape": os.environ.get("BT_SHAPE")}


def input_identity(dataset: str, scale: float, source: str | None) -> dict[str, Any]:
    """Which data `dataset` read at `scale`: its files and their hashes, or its generator."""
    if dataset in GENERATED:
        return {"kind": "generated", "generator": GENERATED[dataset], "scale": scale}
    if dataset in CORPUS_BENCHMARKS:
        return {"kind": "unrecorded", "reason": f"{dataset} is a file corpus, not named tables"}
    try:
        uris = table_uris(SOURCE_FOR[dataset], scale, source)
    except ValueError as exc:
        return {"kind": "unrecorded", "reason": str(exc)}
    return {"kind": "files", "tables": {name: _table(uri) for name, uri in uris.items()}}


def _table(uri: str) -> dict[str, Any]:
    if "://" in uri:
        return {"uri": uri, "files": None, "reason": "remote; stage it locally to hash it"}
    paths = sorted(glob.glob(uri))
    # Threads, because `hashlib` releases the GIL while it hashes: a 100 GB sf100 input is
    # hashed in parallel across its files, once per run and never inside a timing.
    with concurrent.futures.ThreadPoolExecutor() as pool:
        return {"uri": uri, "files": list(pool.map(_parquet_file, paths))}


def _parquet_file(path: str) -> dict[str, Any]:
    meta = pq.ParquetFile(path).metadata
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 23):
            digest.update(chunk)
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "rows": meta.num_rows,
        "row_groups": meta.num_row_groups,
        "codec": meta.row_group(0).column(0).compression if meta.num_row_groups else None,
        "sha256": digest.hexdigest(),
    }


def render_board(paths: list[str], relative_to: str) -> str:
    """A markdown board, one row per run record in `paths`, each cell linking its record.

    A ratio is the geomean of Batcher's time over the comparator's, below 1.0 a win: the median
    of paired rounds with its 95% interval over cases, or best-of-N, labelled, from a record
    older than paired rounds. It comes from the repeat whose DuckDB ratio is the median of
    the record's repeats. Its denominator is every case the
    run selected, so a case that failed, errored or went unverified still counts, and a
    registered case the run left out is listed beside them.
    """
    heads = ["Suite", "vs DuckDB", "vs Polars", "Wins vs DuckDB", "Worst vs DuckDB"]
    lines = [
        "| " + " | ".join([*heads, "Not compared", "Code"]) + " |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        link = os.path.relpath(path, relative_to)
        lines.append(_board_row(record, link))
    return "\n".join(lines)


def _board_row(record: dict[str, Any], link: str) -> str:
    args, manifest = record["args"], record.get("manifest", {})
    by_engine = [{s["engine"]: s for s in run} for run in record["summaries"]]
    duck = [_headline(run["duckdb"]) for run in by_engine if "duckdb" in run]
    pick = by_engine[_median_index(duck)] if duck else (by_engine[0] if by_engine else {})
    cases = len(record["runs"][0]) if record["runs"] else 0
    not_run = sum(len(d["not_run"]) for d in manifest.get("datasets", {}).values())
    duckdb = pick.get("duckdb")
    excluded = duckdb["excluded"] if duckdb else {}
    worst = duckdb.get("worst") if duckdb else None
    gaps = [f"{n} {why}" for why, n in sorted(excluded.items())]
    gaps += [f"{not_run} not run"] if not_run else []
    suite = f"{args['benchmark']} {args['scale']:g}" + (" scan" if args.get("scan") else "")
    spread = f", median of {len(duck)}" if len(duck) > 1 else ""

    def cell(text: str) -> str:
        return f"[{text}]({link})"

    cells = [
        suite,
        cell(_ratio(duckdb) + spread) if duckdb else "",
        cell(_ratio(pick["polars"])) if "polars" in pick else "",
        cell(f"{duckdb['wins']} of {cases}") if duckdb else "",
        cell(f"{worst[0]} {worst[1]:.2f}x") if worst else "",
        cell(", ".join(gaps)) if gaps else "",
        cell(record["fingerprint"]["git_sha"]),
    ]
    return "| " + " | ".join(cells) + " |"


def _headline(summary: dict[str, Any]) -> float:
    """A summary's headline ratio: its paired median, or best-of-N in an older record."""
    median = summary.get("median_value")
    return summary["value"] if median is None or math.isnan(median) else median


def _ratio(summary: dict[str, Any]) -> str:
    """The headline ratio as a cell, naming which statistic it is.

    A record written before rounds were paired has only best-of-N, an optimistic tail that is
    not comparable with a median, so such a cell says so rather than passing for one.
    """
    if summary.get("median_value") is None or math.isnan(summary["median_value"]):
        return f"{summary['value']:.3f} (best-of-N)"
    interval = summary.get("interval")
    bounds = f" [{interval[0]:.3f}, {interval[1]:.3f}]" if interval else ""
    return f"{summary['median_value']:.3f}{bounds}"


def _median_index(values: list[float]) -> int:
    """The index of the median of `values`; the lower middle one when there are two."""
    middle = statistics.median_low(values)
    return values.index(middle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    board = sub.add_parser("board", help="print a board drawn from run records")
    board.add_argument("records", nargs="+", help="run records written by run.py --json-out")
    board.add_argument(
        "--relative-to",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="directory the links are relative to (default: benchmarks/)",
    )
    args = parser.parse_args()
    print(render_board(args.records, args.relative_to))
    return 0


if __name__ == "__main__":
    sys.exit(main())
