"""Differential tests: list min/max type-generality + precision, and float membership.

Each test pins a bug-hunt defect. Before the fix the engine diverged from DuckDB;
after it they agree.

- ``list_min``/``list_max`` cast the child to Float64, which nulled non-numeric
  elements (strings/bools/dates) and lost integer precision above 2^53 — returning a
  value not even in the list. They must preserve the element type and be exact.
- ``list_contains``/``list_position`` compared floats raw, so ``-0.0`` and ``0.0``
  (one value under DuckDB and the engine's GROUP BY/join keys) failed to match.
"""

from __future__ import annotations

import datetime
from decimal import Decimal

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same

pytestmark = pytest.mark.differential


def test_list_min_max_over_strings(duck):
    """list_min/list_max on a string list return the lexical extreme, not null."""
    t = pa.table(
        {
            "a": pa.array(
                [["banana", "apple", "cherry"], [], None, ["z"]],
                type=pa.list_(pa.string()),
            )
        }
    )
    out = bt.from_arrow(t).select(mn=bt.col("a").list.min(), mx=bt.col("a").list.max()).collect()
    duck.register("t", t)
    assert_same(out, duck.sql("SELECT list_min(a) AS mn, list_max(a) AS mx FROM t"))


def test_list_min_max_integer_precision(duck):
    """list_min/list_max stay exact for i64 elements above 2^53 (no f64 rounding)."""
    t = pa.table(
        {
            "a": pa.array(
                [
                    [(1 << 53) + 1, (1 << 53) + 2, 9223372036854775807],
                    [9223372036854775807, 1],
                    [100, 200],
                ],
                type=pa.list_(pa.int64()),
            )
        }
    )
    out = bt.from_arrow(t).select(mn=bt.col("a").list.min(), mx=bt.col("a").list.max()).collect()
    duck.register("t", t)
    assert_same(out, duck.sql("SELECT list_min(a) AS mn, list_max(a) AS mx FROM t"))


_ROWS = [[3, -7, 3, None, 12], [], None, [None, None], [5], [-2, -2], [0, 9, 9, -11]]


def _element(element: pa.DataType, v: int | None):
    """`v` as a value of `element`, keeping the order of the integers it is built from."""
    if v is None or pa.types.is_integer(element):
        return v
    if pa.types.is_date(element):
        return datetime.date(2022, 1, 1) + datetime.timedelta(days=v)
    if pa.types.is_timestamp(element):
        return 1_700_000_000_000_000 + v * 1_000_003
    return Decimal(v) / 8


@pytest.mark.parametrize(
    "element",
    [pa.int64(), pa.int32(), pa.int16(), pa.date32(), pa.decimal128(12, 3), pa.timestamp("us")],
    ids=str,
)
def test_list_min_max_over_primitive_elements(duck, element):
    """Each row's exact extreme: null elements skipped, ties, null, empty and all-null rows."""
    rows = [None if r is None else [_element(element, v) for v in r] for r in _ROWS]
    t = pa.table({"a": pa.array(rows, type=pa.list_(element))})
    out = bt.from_arrow(t).select(mn=bt.col("a").list.min(), mx=bt.col("a").list.max()).collect()
    duck.register("t", t)
    assert_same(out, duck.sql("SELECT list_min(a) AS mn, list_max(a) AS mx FROM t"))


def test_list_contains_position_fold_negative_zero(duck):
    """list_contains/list_position treat -0.0 and 0.0 as one value, matching DuckDB."""
    t = pa.table({"a": pa.array([[0.0], [-0.0], [1.0, -0.0]], type=pa.list_(pa.float64()))})
    out = (
        bt.from_arrow(t)
        .select(
            c=bt.col("a").list.contains(0.0),
            p=bt.col("a").list.position(-0.0),
        )
        .collect()
    )
    duck.register("t", t)
    assert_same(
        out,
        duck.sql("SELECT list_contains(a, 0.0) AS c, list_position(a, -0.0) AS p FROM t"),
    )
