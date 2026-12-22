"""A sum pushed below a join to a Parquet dimension whose key proved unique by ascending, vs DuckDB.

A Parquet footer carries no distinct count, so a dimension's surrogate key could never prove
itself unique, and `pre_aggregation_through_join` declined every join to one: TPC-DS q2 joined
21.6M sales rows to `date_dim` before summing them by week. A small table's key that strictly
ascends in storage now carries its row count as an exact distinct count, which is the proof.
A key that ascends but repeats a value must not pass as unique: pushing the sum below a join that
duplicates rows would count those rows once instead of twice. Both are held to DuckDB, and to
whether the uniqueness proof was given.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same

pytestmark = pytest.mark.differential

_DAYS = 70

_QUERY = """
SELECT d_week,
       sum(CASE WHEN d_day = 0 THEN price ELSE NULL END) AS first_day,
       sum(price) AS total,
       count(*) AS n
FROM sales, dim
WHERE d_sk = sold
GROUP BY d_week
"""


def _dim(repeat_a_key: bool) -> pa.Table:
    keys = list(range(1_000, 1_000 + _DAYS))
    if repeat_a_key:
        keys[10] = keys[9]  # still ascending, no longer unique
    return pa.table(
        {
            "d_sk": keys,
            "d_week": [i // 7 for i in range(_DAYS)],
            "d_day": [i % 7 for i in range(_DAYS)],
        }
    )


def _sales() -> pa.Table:
    n = 5_000
    return pa.table(
        {
            "sold": [1_000 + (i * 13) % _DAYS for i in range(n)],
            "price": [None if i % 17 == 0 else float(i % 101) for i in range(n)],
        }
    )


@pytest.fixture
def proved_unique(monkeypatch):
    """Every answer the join-uniqueness proof gave while the query was planned."""
    from batcher.kyber.rules.agg_pushdown import rules

    seen: list[bool] = []
    real = rules._right_unique_on_keys

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out)
        return out

    monkeypatch.setattr(rules, "_right_unique_on_keys", spy)
    return seen


@pytest.mark.parametrize("repeat_a_key", [False, True], ids=["unique", "repeated"])
def test_a_sum_below_a_join_to_an_ascending_key_matches_duckdb(
    duck, proved_unique, tmp_path, repeat_a_key
):
    paths = {}
    for name, table in (("dim", _dim(repeat_a_key)), ("sales", _sales())):
        paths[name] = tmp_path / f"{name}.parquet"
        pq.write_table(table, paths[name])
        duck.register(name, table)
    session = bt.Session()
    for name, path in paths.items():
        session.register(name, bt.read.parquet(str(path)))
    got = session.sql(_QUERY).collect()
    assert proved_unique, "the uniqueness proof was never asked for"
    assert any(proved_unique) is not repeat_a_key
    assert_same(got, duck.sql(_QUERY))
