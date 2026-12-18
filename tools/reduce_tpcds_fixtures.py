"""Reduce TPC-DS to the rows each query the sf0.1 suite runs empty needs to return rows.

At sf0.1 some TPC-DS queries return no rows: their parameters name dates, states or
managers the small dataset never generated. An empty result compares equal on every engine,
so those cases pass the correctness gate without checking anything. This writes a small
fixture on which each of them is productive, for
``tests/differential/test_diff_tpcds_productive.py``. The benchmark suite is unchanged and
still runs them empty.

For each query that is empty at sf0.1, it starts from the sf1 tables, the smallest scale at
which all of them return rows, with decimals cast to DOUBLE as the suite's loader casts them
to float64 for every engine. It then removes rows by delta debugging for as long as DuckDB
says two things still hold: the query returns a row with a non-null value, and one stored
mutation of a predicate or aggregate changes the answer. The mutation is the first candidate
in `CANDIDATES` that changes the sf1 answer, so a test on the fixture can show it would
catch that mutation.

The tables live only in one DuckDB connection with a 1 GB budget, loaded straight from
parquet into its own storage, and Python holds row positions. Loading them as Arrow first
cost 2.9 GB of resident memory for 1.1 GB of data. Over registered Arrow tables, DuckDB ran
q64 at sf0.1 until it had spilled 42.9 GiB and failed; over its own storage, as the benchmark
harness loads it, every sf0.1 query finishes in under a second.

Output, under ``tests/differential/data/tpcds_productive/``: one parquet per table holding
the union of every fixture's rows, with a ``__fixtures`` column naming the queries each row
belongs to, and ``fixtures.json`` recording each query's mutation. Deterministic for a given
DuckDB version, which ``fixtures.json`` records. Re-run it only when the query set or DuckDB
changes; the output is committed.

Usage:
    python tools/reduce_tpcds_fixtures.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "benchmarks"), os.path.join(REPO, "tests")]

from _harness import assert_same_for_query  # noqa: E402
from sources.tables import TPCDS_LOCAL, TPCDS_TABLES, ensure_tpcds_data  # noqa: E402
from suites.standard._vendored import load_queries  # noqa: E402
from suites.standard.tpcds import QUERY_FILE  # noqa: E402

OUT = os.path.join(REPO, "tests", "differential", "data", "tpcds_productive")
TAG = "__fixtures"

#: One-token rewrites, tried in order; one occurrence is rewritten at a time.
CANDIDATES = (
    (r"\bsum\(", "max("),
    (r"\bavg\(", "max("),
    (r"\bmax\(", "min("),
    (r"\bmin\(", "max("),
    (r"\bcount\((?!\*)(?!distinct)", "count(DISTINCT "),
    (r" >= ", " > "),
    (r" <= ", " < "),
    (r" > ", " >= "),
    (r" < ", " <= "),
    (r"\bbetween\b", "NOT BETWEEN"),
    (r" = '", " <> '"),
)


def _edits(sql: str):
    """Every candidate one-token edit of `sql`, as ``{"offset", "from", "to"}``, in order."""
    for pattern, replacement in CANDIDATES:
        for m in re.finditer(pattern, sql, flags=re.IGNORECASE):
            yield {"offset": m.start(), "from": m.group(0), "to": replacement}


def apply(sql: str, edit: dict) -> str:
    """`sql` with `edit` applied."""
    start = edit["offset"]
    return sql[:start] + edit["to"] + sql[start + len(edit["from"]) :]


def _connect(spill: str) -> duckdb.DuckDBPyConnection:
    """One connection for the whole run, bounded because it runs thousands of queries."""
    limits = {"memory_limit": "1GB", "threads": 4, "max_temp_directory_size": "8GB"}
    return duckdb.connect(config={**limits, "temp_directory": spill})


def _load(con: duckdb.DuckDBPyConnection, scale: float, names) -> dict[str, int]:
    """Load each named table at `scale` as ``base_<name>``, and return its row count.

    A ``__row`` column holds each row's position in its parquet file, which is what the
    reduction keeps or drops. Decimals become DOUBLE, as `sources.tables._normalize_types`
    makes them float64 for every engine the suite runs.
    """
    ensure_tpcds_data(scale, TPCDS_LOCAL)
    counts = {}
    for t in names:
        files = glob.glob(os.path.join(TPCDS_LOCAL, f"sf{scale:g}", t, "*.parquet"))
        if len(files) != 1:  # `__row` is a position within one file
            raise SystemExit(f"{t}: expected one parquet file at sf{scale:g}, found {len(files)}")
        src = f"read_parquet('{files[0]}', file_row_number = true)"
        columns = [
            f'CAST("{c}" AS DOUBLE) AS "{c}"' if kind.startswith("DECIMAL") else f'"{c}"'
            for c, kind, *_ in con.sql(f"DESCRIBE SELECT * FROM {src}").fetchall()
            if c != "file_row_number"
        ]
        select = f"SELECT file_row_number AS __row, {', '.join(columns)} FROM {src}"
        con.execute(f'CREATE OR REPLACE TABLE "base_{t}" AS {select}')
        [(counts[t],)] = con.sql(f'SELECT count(*) FROM "base_{t}"').fetchall()
    return counts


def _positions(con: duckdb.DuckDBPyConnection, t: str, rows: np.ndarray | None) -> str:
    """A query for the rows of ``base_<t>`` at positions `rows` (all when None), in file order."""
    if rows is None:
        return f'SELECT * EXCLUDE (__row) FROM "base_{t}" ORDER BY __row'
    con.register("__keep", pa.table({"__row": pa.array(rows, pa.int64())}))
    keep = "__row IN (SELECT __row FROM __keep)"
    return f'SELECT * EXCLUDE (__row) FROM "base_{t}" WHERE {keep} ORDER BY __row'


def _keep(con: duckdb.DuckDBPyConnection, t: str, rows: np.ndarray | None = None) -> None:
    """Make table `t`, the one the query reads, the rows of ``base_<t>`` at `rows`."""
    con.execute(f'CREATE OR REPLACE TABLE "{t}" AS {_positions(con, t, rows)}')


def _drop(con: duckdb.DuckDBPyConnection, names) -> None:
    """Drop `names`, so a table `_used` missed fails the next query instead of being stale."""
    for name in names:
        con.execute(f'DROP TABLE IF EXISTS "{name}"')
        con.execute(f'DROP TABLE IF EXISTS "base_{name}"')


def _run(con: duckdb.DuckDBPyConnection, sql: str) -> pa.Table | None:
    try:
        return con.sql(sql).to_arrow_table()
    except duckdb.Error:
        return None


def _productive(t: pa.Table | None) -> bool:
    return t is not None and t.num_rows > 0 and any(c.null_count < len(c) for c in t.columns)


def _differs(a: pa.Table | None, b: pa.Table | None, sql: str) -> bool:
    """Whether the differential test's own comparison tells `b`'s rows from `a`'s.

    Columns are paired by position: an edit inside an unaliased aggregate renames its column
    (``sum(x)`` becomes ``max(x)``), and a fixture that only shows the new name is no test
    of the data.
    """
    if a is None or b is None or a.num_columns != b.num_columns:
        return False  # a mutation that errors or reshapes the result proves nothing
    try:
        assert_same_for_query(b.rename_columns(a.column_names), a, sql)
    except AssertionError:
        return True
    return False


def _empty_at_sf01(con: duckdb.DuckDBPyConnection, queries: dict[str, str]) -> list[str]:
    _load(con, 0.1, TPCDS_TABLES)
    for t in TPCDS_TABLES:
        _keep(con, t)
    empty = [name for name, sql in queries.items() if _run(con, sql).num_rows == 0]
    _drop(con, TPCDS_TABLES)
    return empty


def _ddmin(holds, rows: np.ndarray) -> np.ndarray:
    """The rows left after removing every chunk whose removal keeps `holds` true."""
    n = 2
    while len(rows):
        chunks = np.array_split(rows, min(n, len(rows)))
        kept: list[np.ndarray] = []
        for i, chunk in enumerate(chunks):
            rest = kept + list(chunks[i + 1 :])
            if not holds(np.concatenate(rest) if rest else rows[:0]):
                kept.append(chunk)
        rows = np.concatenate(kept) if kept else rows[:0]
        if len(kept) == len(rows):  # single rows, none removable
            return rows
        n = 2 * len(kept)
    return rows


def _used(sql: str) -> list[str]:
    return [t for t in TPCDS_TABLES if re.search(rf"\b{t}\b", sql)]


def reduce(
    con: duckdb.DuckDBPyConnection, name: str, sql: str
) -> tuple[dict[str, np.ndarray], dict]:
    """The row positions of each table the fixture for `name` keeps, and its edit."""
    used = _used(sql)
    idx = {t: np.arange(n, dtype=np.int64) for t, n in _load(con, 1, used).items()}
    for t in used:
        _keep(con, t)
    original = _run(con, sql)
    if not _productive(original):
        raise SystemExit(f"{name} returns no productive row at sf1")
    found = (e for e in _edits(sql) if _differs(original, _run(con, apply(sql, e)), sql))
    mutation = next(found, None)
    if mutation is None:
        raise SystemExit(f"{name}: no candidate mutation changes the sf1 answer")
    mutated = apply(sql, mutation)

    def holds(t: str, rows: np.ndarray) -> bool:
        _keep(con, t, rows)
        result = _run(con, sql)
        return _productive(result) and _differs(result, _run(con, mutated), sql)

    changed = True
    while changed:
        changed = False
        for t in sorted(used, key=lambda t: -len(idx[t])):
            before = len(idx[t])
            idx[t] = _ddmin(lambda rows, t=t: holds(t, rows), idx[t])
            _keep(con, t, idx[t])
            changed |= len(idx[t]) < before
    _drop(con, used)
    return idx, mutation


def main() -> None:
    queries = load_queries(QUERY_FILE)
    with tempfile.TemporaryDirectory() as spill:
        con = _connect(spill)
        record, owners = _reduce_all(con, queries)
        _write(con, owners)
        con.close()
    meta = {"duckdb": duckdb.__version__, "scale": 1, "queries": record}
    with open(os.path.join(OUT, "fixtures.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")


def _reduce_all(con: duckdb.DuckDBPyConnection, queries: dict[str, str]):
    """Each sf0.1-empty query's fixture record, and which queries own each table row."""
    owners: dict[str, dict[int, set[str]]] = {}
    record: dict[str, dict] = {}
    for name in _empty_at_sf01(con, queries):
        started = time.time()
        idx, mutation = reduce(con, name, queries[name])
        for t, rows in idx.items():
            tagged = owners.setdefault(t, {})
            for r in rows.tolist():
                tagged.setdefault(r, set()).add(name)
        record[name] = {"mutation": mutation, "rows": {t: len(r) for t, r in idx.items()}}
        print(name, record[name]["rows"], f"{time.time() - started:.0f}s", flush=True)
    return record, owners


def _write(con: duckdb.DuckDBPyConnection, owners: dict[str, dict[int, set[str]]]) -> None:
    """One parquet per table: every row some fixture keeps, tagged with the queries it serves."""
    os.makedirs(OUT, exist_ok=True)
    for t, owned in owners.items():
        order = sorted(owned)
        _load(con, 1, [t])
        kept = con.sql(_positions(con, t, np.array(order, dtype=np.int64))).to_arrow_table()
        if kept.num_rows != len(order):
            raise SystemExit(f"{t}: wrote {kept.num_rows} rows for {len(order)} positions")
        tags = pa.array([sorted(owned[r]) for r in order], pa.list_(pa.string()))
        pq.write_table(kept.append_column(TAG, tags), os.path.join(OUT, f"{t}.parquet"))
        _drop(con, [t])


if __name__ == "__main__":
    main()
