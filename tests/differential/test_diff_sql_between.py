"""``BETWEEN`` and its ``ASYMMETRIC`` / ``SYMMETRIC`` modifiers, against DuckDB.

``BETWEEN SYMMETRIC`` swaps reversed bounds, so ``a BETWEEN SYMMETRIC 10 AND 1`` is
``a BETWEEN 1 AND 10``. The translator read it as plain ``BETWEEN`` and answered with no
rows. DuckDB refuses the modifier, so there is no answer to match, and Batcher refuses it
too rather than answer one DuckDB does not give. ``ASYMMETRIC`` is plain ``BETWEEN``, which
both engines accept.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher._internal.errors import SQLUnsupportedError

pytestmark = pytest.mark.differential

duckdb = pytest.importorskip("duckdb")

_T = pa.table({"a": pa.array([0, 1, 5, 10, 11, None], pa.int64())})


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a FROM t WHERE a BETWEEN 1 AND 10",
        "SELECT a FROM t WHERE a BETWEEN 10 AND 1",
        "SELECT a FROM t WHERE a BETWEEN ASYMMETRIC 1 AND 10",
        "SELECT a FROM t WHERE a BETWEEN ASYMMETRIC 10 AND 1",
        "SELECT a, a NOT BETWEEN ASYMMETRIC 1 AND 10 AS r FROM t",
    ],
)
def test_between_matches_duckdb(duck, query):
    duck.register("t", _T)
    assert_same(bt.sql(query, t=_T).collect(), duck.sql(query))


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a FROM t WHERE a BETWEEN SYMMETRIC 10 AND 1",
        "SELECT a FROM t WHERE a NOT BETWEEN SYMMETRIC 10 AND 1",
        "SELECT a BETWEEN SYMMETRIC 1 AND 10 AS r FROM t",
    ],
)
def test_between_symmetric_is_refused_as_duckdb_refuses_it(duck, query):
    duck.register("t", _T)
    with pytest.raises(duckdb.Error):
        duck.sql(query).fetchall()
    with pytest.raises(SQLUnsupportedError, match="BETWEEN SYMMETRIC"):
        bt.sql(query, t=_T)
