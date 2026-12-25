"""A slice of a union column holds the slice's rows, not the parent's first ones.

A slice crosses the C Data Interface as an offset, and for a sparse union that offset reached the
type ids and not the values: every row past the first slice came back wrong, with no error.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher._internal.native import engine

pytestmark = pytest.mark.unit

_ROWS = 20


def _union(kind: str) -> pa.Array:
    ids = pa.array([i % 2 for i in range(_ROWS)], pa.int8())
    children = [pa.array([str(i) for i in range(_ROWS)]), pa.array(range(_ROWS))]
    if kind == "sparse":
        return pa.UnionArray.from_sparse(ids, children)
    return pa.UnionArray.from_dense(ids, pa.array(range(_ROWS), pa.int32()), children)


def _nested(kind: str, shape: str) -> pa.Array:
    union = _union(kind)
    if shape == "struct":
        return pa.StructArray.from_arrays([union], ["u"])
    if shape == "list":
        return pa.ListArray.from_arrays(list(range(_ROWS + 1)), union)
    if shape == "fixed":
        return pa.FixedSizeListArray.from_arrays(union, 1)
    return union


@pytest.mark.parametrize("shape", ["plain", "struct", "list", "fixed"])
@pytest.mark.parametrize("kind", ["sparse", "dense"])
@pytest.mark.parametrize("cut", [(0, _ROWS), (13, 4), (0, 3), (19, 1), (5, 0)])
def test_a_slice_keeps_its_rows(kind, shape, cut):
    table = pa.table({"k": range(_ROWS), "v": _nested(kind, shape)}).slice(*cut)
    want = table.to_pylist()
    assert bt.from_arrow(table).collect(distributed=False).to_pylist() == want
    kept = bt.from_arrow(table).filter(col("k") % 2 == 0).collect(distributed=False)
    assert kept.to_pylist() == [r for r in want if r["k"] % 2 == 0]


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_a_shuffled_slice_keeps_its_rows(kind):
    """The distributed path's own way in: batches handed straight to the partitioner."""
    [batch] = pa.table({"k": range(_ROWS), "v": _union(kind)}).slice(7, 9).to_batches()
    parts = engine().partition_batches([batch], [0], 4)
    rows = [r for bucket in parts for b in bucket for r in b.to_pylist()]
    assert sorted(rows, key=lambda r: r["k"]) == batch.to_pylist()


@pytest.mark.parametrize("kind", ["sparse", "dense"])
def test_a_filter_that_keeps_nothing_returns_an_empty_union(kind):
    table = pa.table({"k": range(_ROWS), "v": _union(kind)})
    got = bt.from_arrow(table).filter(col("k") > _ROWS).collect(distributed=False)
    assert (got.num_rows, got.column_names) == (0, ["k", "v"])
    assert got.schema.field("v").type == table.schema.field("v").type
