"""`avg` over a DECIMAL column is the exact sum divided once, as DuckDB computes it.

Summing the decimals as floats and dividing by the scale and then the count left the mean a
bit or two from the correctly rounded quotient: `-2278.68 / 3` came back `-759.5600000000001`.
The comparison helpers tolerate that much float error, so these queries turn the last bit into
something discrete: an equality with the literal, a distinct count, and the `rank()` tie that
TPC-DS q44 broke at sf10 (two items averaging `-759.56` ranked 8th and 9th, not both 8th).
"""

from __future__ import annotations

import decimal

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

# Groups whose exact means tie at -759.56, beside ones that sit a hair either side of it.
_GROUPS = {
    1: ["-759.56"] * 3,
    2: ["-759.56"],
    3: ["-759.55", "-759.57"],
    4: ["-759.65"] * 11 + ["-759.66"],
    5: ["-759.57"],
    6: ["0.10", "0.20", "0.30"],
    7: [None, "-759.56"],
}


def _table() -> pa.Table:
    keys, values = [], []
    for k, vs in _GROUPS.items():
        keys += [k] * len(vs)
        values += [None if v is None else decimal.Decimal(v) for v in vs]
    return pa.table({"k": pa.array(keys, pa.int64()), "x": pa.array(values, pa.decimal128(7, 2))})


_QUERIES = [
    "SELECT k, rank() OVER (ORDER BY a) AS r FROM (SELECT k, avg(x) AS a FROM t GROUP BY k) "
    "ORDER BY k",
    "SELECT count(*) AS n FROM (SELECT k, avg(x) AS a FROM t GROUP BY k) WHERE a = -759.56",
    "SELECT count(DISTINCT a) AS n FROM (SELECT k, avg(x) AS a FROM t GROUP BY k)",
    "SELECT k FROM (SELECT k, avg(x) AS a FROM t GROUP BY k) WHERE a = 0.2 ORDER BY k",
    "SELECT avg(x) = -759.56 AS tie FROM t WHERE k IN (1, 2)",
]


@pytest.mark.parametrize("query", _QUERIES)
def test_a_decimal_mean_is_the_correctly_rounded_quotient(duck, query):
    table = _table()
    duck.register("t", table)
    session = bt.Session()
    session.register("t", table)
    assert_same_for_query(session.sql(query).collect(), duck.sql(query), query)
