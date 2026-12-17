"""An aggregate grouping on Parquet strings read as dictionary codes returns what DuckDB returns.

When a plan reads a string column of its driving Parquet scan only as a group key, directly over
filters on that scan (TPC-H q1's `l_returnflag, l_linestatus`), the engine's row-group read hands
the column over dictionary-encoded and the aggregate groups on its codes
(`bc_interp::dictionary_group_keys`, `bc_runtime`'s `group::codes`). These tests hold that to DuckDB
over files written with dictionary encoding and one written without it, with NULL keys, a key value
only rows the filter rejects carry, a filter keeping most of each row group and one keeping little,
a key the filter also reads, and a key beside one that is not a dictionary.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_FILES = 3
_ROWS = 4_000
_ROW_GROUP = 400


def _part(part: int) -> pa.Table:
    rows = range(part * _ROWS, (part + 1) * _ROWS)
    # `d < 19` keeps 95% of a row group; the third file's first row groups keep half and none.
    d = [
        (i % 2) * 19
        if part == 2 and i % _ROWS < 400
        else 19
        if part == 2 and i % _ROWS < 800
        else i % 20
        for i in rows
    ]
    return pa.table(
        {
            "rf": pa.array(
                [
                    None if i % 37 == 0 else "Z" if dd == 19 and i % 3 == 0 else "ANR"[i % 3]
                    for i, dd in zip(rows, d, strict=True)
                ]
            ),
            "ls": pa.array(["F", "O"][i % 2] for i in rows),
            "d": pa.array(d, pa.int64()),
            "q": pa.array([i % 50 for i in rows], pa.int64()),
            "v": pa.array([float(i % 997) + 0.5 for i in rows]),
        }
    )


_QUERIES = [
    # q1's shape: two dictionary keys, a filter keeping most rows; "Z" groups must not appear.
    "SELECT rf, ls, sum(v) AS s, count(*) AS n, avg(q) AS a FROM t WHERE d < 19 "
    "GROUP BY rf, ls ORDER BY rf, ls",
    "SELECT rf, count(*) AS n FROM t WHERE d < 19 GROUP BY rf ORDER BY rf",
    # The filter reads `rf`, so only `ls` is handed over encoded.
    "SELECT rf, ls, sum(v) AS s FROM t WHERE rf <> 'N' AND d < 19 GROUP BY rf, ls ORDER BY rf, ls",
    # A dictionary key beside an integer one the filter also reads.
    "SELECT rf, d, count(*) AS n FROM t WHERE d < 10 GROUP BY rf, d ORDER BY rf, d",
    # A filter keeping a quarter of the rows: the morsels are gathered, not masked.
    "SELECT ls, rf, max(v) AS m FROM t WHERE d < 5 GROUP BY ls, rf ORDER BY ls, rf",
]


@pytest.fixture(scope="module")
def table_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dictionary_keys")
    (root / "t").mkdir()
    for part in range(_FILES):
        pq.write_table(
            _part(part),
            root / "t" / f"{part}.parquet",
            row_group_size=_ROW_GROUP,
            use_dictionary=part != 1,
        )
    return root, pa.concat_tables(_part(p) for p in range(_FILES))


@pytest.fixture
def row_group_reads(monkeypatch):
    """Force the engine's row-group read on these small files; count the reads it took."""
    import batcher.core as core
    from batcher.api.orchestration import chunked

    monkeypatch.setattr(chunked, "units_worthy", lambda _bytes: True)
    seen: list[int] = []
    real = core.execute_local_parquet

    def spy(*args, **kwargs):
        seen.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "execute_local_parquet", spy)
    return seen


@pytest.mark.parametrize("query", _QUERIES)
def test_grouping_on_dictionary_codes_matches_duckdb(duck, table_root, row_group_reads, query):
    root, whole = table_root
    duck.register("t", whole)
    session = bt.Session()
    session.register("t", bt.read.parquet(str(root / "t" / "*.parquet")))
    got = session.sql(query).collect()
    assert row_group_reads, "the query did not take the engine's row-group read"
    assert_same_for_query(got, duck.sql(query), query)
