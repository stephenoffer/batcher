"""Per-column scan cost: the same single-column queries timed in Batcher and DuckDB.

A TPC-H query over Parquet spends most of its CPU decoding, and it reads several columns, so its
total says little about which column costs what. Each query here reads one column, or one
column's worth of work, through the scan `run.py --scan` binds, so the CPU difference can be
read column by column. It also prints the layout of the first `lineitem` file, because what a
column costs to decode depends on its type, encoding and compression.

Run it as a job step after staging the data (see `submit.py`):

    sh python benchmarks/cluster/anyscale/colcost.py --scale 100 --source /mnt/local_storage/tpch
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyarrow.parquet as pq

from engines import get
from envinfo import require_release_build
from sources import tables as src

QUERIES = {
    "orderkey-sum": "SELECT sum(l_orderkey) FROM lineitem",
    "qty-sum": "SELECT sum(l_quantity) FROM lineitem",
    "price-sum": "SELECT sum(l_extendedprice) FROM lineitem",
    "date-filter": "SELECT count(*) FROM lineitem WHERE l_shipdate <= DATE '1998-09-02'",
    "flag-filter": "SELECT count(*) FROM lineitem WHERE l_returnflag = 'R'",
    "flag-group": "SELECT l_returnflag, count(*) FROM lineitem GROUP BY l_returnflag",
    "two-flag-group": (
        "SELECT l_returnflag, l_linestatus, count(*) FROM lineitem GROUP BY l_returnflag, "
        "l_linestatus"
    ),
    "comment-length": "SELECT sum(length(l_comment)) FROM lineitem",
    "q1-arithmetic": (
        "SELECT sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)), avg(l_discount) "
        "FROM lineitem"
    ),
}


def _q1(where: bool) -> str:
    """TPC-H q1 as the suite runs it, or with its 98.6%-selective `WHERE` removed."""
    from suites.standard.tpch import QUERIES as TPCH

    sql = TPCH["tpch-q1"]
    return sql if where else re.sub(r"(?is)\bwhere\b.*?(?=\bgroup\s+by\b)", "", sql)


QUERIES["q1"] = _q1(where=True)
QUERIES["q1-no-where"] = _q1(where=False)


def _describe(uri: str) -> None:
    """The first file's row groups, and each column's type, encodings and sizes."""
    files = sorted(glob.glob(uri))
    meta = pq.ParquetFile(files[0]).metadata
    print(f"{len(files)} files; first: {meta.num_row_groups} row groups, {meta.num_rows} rows")
    print(pq.ParquetFile(files[0]).schema_arrow)
    group = meta.row_group(0)
    for i in range(group.num_columns):
        c = group.column(i)
        print(
            f"  {c.path_in_schema:10} {c.physical_type:12} {c.compression:8} "
            f"{','.join(c.encodings):40} {c.total_compressed_size >> 10:7} KiB -> "
            f"{c.total_uncompressed_size >> 10:7} KiB"
        )


def _timed(run, sql: str, repeat: int) -> tuple[float, float]:
    """`(wall_ms, cpu_ms)` of the fastest of `repeat` runs, after one warm-up."""
    run(sql)
    best = (float("inf"), 0.0)
    for _ in range(repeat):
        t0, c0 = time.perf_counter(), time.process_time()
        run(sql)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        if wall < best[0]:
            best = (wall, cpu)
    return best[0] * 1000, best[1] * 1000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scale", type=float, default=100)
    p.add_argument("--source", required=True)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--only", default="", help="comma-separated query names")
    p.add_argument("--engines", default="batcher,duckdb", help="comma-separated engines")
    args = p.parse_args()
    require_release_build()

    uris = {"lineitem": src.table_uris("tpch", args.scale, args.source)["lineitem"]}
    _describe(uris["lineitem"])
    rename = src.scan_rename("tpch", uris)
    names = [n for n in args.only.split(",") if n] or list(QUERIES)
    results: dict[str, dict[str, tuple[float, float]]] = {n: {} for n in names}
    engines = args.engines.split(",")
    for engine in engines:
        run = get(engine).sql_runner_scan(uris, rename)
        for name in names:
            results[name][engine] = _timed(run, QUERIES[name], args.repeat)
            wall, cpu = results[name][engine]
            line = f"COLCOST {engine:8} {name:16} wall_ms={wall:9.1f} cpu_ms={cpu:10.1f}"
            print(line, flush=True)
    head = ("query", "bt wall", "bt cpu", "dk wall", "dk cpu", "cpu x")
    print("\n{:16} {:>9} {:>10} {:>9} {:>10} {:>6}".format(*head))
    if engines != ["batcher", "duckdb"]:
        return
    for name in names:
        (bw, bc), (dw, dc) = results[name]["batcher"], results[name]["duckdb"]
        print(f"{name:16} {bw:9.1f} {bc:10.1f} {dw:9.1f} {dc:10.1f} {bc / max(dc, 1e-9):6.2f}")


if __name__ == "__main__":
    main()
