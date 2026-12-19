"""A shared subplan over a Parquet file learns the rows its readers keep, then computes only those.

`api.subplan_reuse` materializes a repeated subtree once and records, for the next run, the
filter every reader of the result applies (`_learn_row_filters`): TPC-DS q39 aggregates a year
of `inventory` in its CTE and reads two months of it back. Both the verdict and the filter are
held against the source objects by weak reference, and a file source could not be weakly
referenced, so neither was ever kept for Parquet: q39 aggregated the whole year on every run.

These tests run a q39-shaped query three times over a Parquet file. Every run must match DuckDB.
The first run materializes every month, which is the control: it shows the narrowing that
follows is the learned filter's doing. The later runs materialize only the two months read.
"""

from __future__ import annotations

import weakref

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_ROWS = 24_000
_QUERY = """
WITH monthly AS (
  SELECT k, m, sum(v) AS s, count(*) AS n FROM t GROUP BY k, m
)
SELECT a.k, a.s AS jan, b.s AS feb FROM monthly a, monthly b
WHERE a.k = b.k AND a.m = 1 AND b.m = 2
ORDER BY a.k
"""


def _table() -> pa.Table:
    return pa.table(
        {
            "k": pa.array([i % 500 for i in range(_ROWS)], pa.int64()),
            "m": pa.array([1 + (i // 500) % 12 for i in range(_ROWS)], pa.int64()),
            "v": pa.array([float(i % 97) for i in range(_ROWS)]),
        }
    )


def test_a_file_source_can_be_held_weakly(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(_table(), path)
    (source,) = bt.read.parquet(str(path))._sources
    assert weakref.ref(source)() is source


def test_the_second_run_materializes_only_the_rows_its_readers_keep(duck, tmp_path, monkeypatch):
    from batcher.api import subplan_reuse

    path = tmp_path / "t.parquet"
    pq.write_table(_table(), path, row_group_size=2_000)
    duck.register("t", _table())
    session = bt.Session()
    session.register("t", bt.read.parquet(str(path)))
    ds = session.sql(_QUERY)

    real = subplan_reuse._materialize
    materialized: list[int] = []

    def spy(target, sources, ctx, distributed):
        table = real(target, sources, ctx, distributed)
        materialized.append(-1 if table is None else table.num_rows)
        return table

    monkeypatch.setattr(subplan_reuse, "_materialize", spy)
    for _ in range(3):
        assert_same_for_query(ds.collect(), duck.sql(_QUERY), _QUERY)
    every_month, two_months = 500 * 12, 500 * 2
    assert materialized == [every_month, two_months, two_months], materialized
