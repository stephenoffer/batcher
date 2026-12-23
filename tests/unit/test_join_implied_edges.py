"""Join reordering sees the equalities a query implies, not only the ones it writes.

TPC-H q9 writes `p_partkey = l_partkey` and `ps_partkey = l_partkey`, so every row it returns
has `p_partkey = ps_partkey`. Without that edge the search could not join the filtered `part`
to `partsupp` before both met `lineitem`, and built an 8,000,000-row `partsupp` at sf10.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher.config import active_config
from batcher.kyber.cardinality import CardinalityEstimator
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.rules.joins import order
from batcher.kyber.rules.joins.order import _with_implied_edges, reorder_joins
from batcher.plan.logical import Join
from batcher.plan.schema import SchemaRef
from batcher.plan.visitor import walk

pytestmark = pytest.mark.unit


class _Leaf:
    def __init__(self, **types: pa.DataType) -> None:
        self._schema = SchemaRef.from_arrow(pa.schema(list(types.items())))

    def available_schema(self) -> SchemaRef:
        return self._schema


def test_a_chained_equality_joins_the_two_ends():
    leaves = [
        _Leaf(l_partkey=pa.int64()),
        _Leaf(p_partkey=pa.int64()),
        _Leaf(ps_partkey=pa.int64()),
    ]
    edges = [((0, "l_partkey"), (1, "p_partkey")), ((2, "ps_partkey"), (0, "l_partkey"))]
    assert _with_implied_edges(edges, leaves) == [*edges, ((1, "p_partkey"), (2, "ps_partkey"))]


def test_no_edge_across_two_types():
    leaves = [_Leaf(k=pa.int64()), _Leaf(k=pa.int64()), _Leaf(k=pa.float64())]
    edges = [((0, "k"), (1, "k")), ((0, "k"), (2, "k"))]
    assert _with_implied_edges(edges, leaves) == edges


def test_a_pair_joined_on_one_column_still_gains_its_other_equality():
    leaves = [
        _Leaf(x=pa.int64(), y=pa.int64()),
        _Leaf(x=pa.int64(), y=pa.int64()),
        _Leaf(y=pa.int64()),
    ]
    edges = [((0, "x"), (1, "x")), ((0, "y"), (2, "y")), ((2, "y"), (1, "y"))]
    assert _with_implied_edges(edges, leaves) == [*edges, ((0, "y"), (1, "y"))]


def test_a_class_of_more_than_three_leaves_keeps_its_written_edges():
    """TPC-DS q31's shape: four instances chained on one column add no edges to the search."""
    leaves = [_Leaf(k=pa.int64()) for _ in range(4)]
    chain = [((i, "k"), (i + 1, "k")) for i in range(3)]
    assert _with_implied_edges(chain, leaves) == chain
    assert len(_with_implied_edges(chain[:2], leaves[:3])) == 3, "a class of three is completed"


def test_a_written_equality_is_not_added_twice():
    leaves = [_Leaf(k=pa.int64()), _Leaf(k=pa.int64())]
    edges = [((0, "k"), (1, "k"))]
    assert _with_implied_edges(edges, leaves) == edges


def _q9_shaped():
    n = 20_000
    lineitem = bt.from_pydict(
        {
            "l_partkey": [i % 200 for i in range(n)],
            "l_suppkey": [i % 7 for i in range(n)],
            "l_qty": [float(i % 50) for i in range(n)],
        }
    )
    part = bt.from_pydict(
        {
            "p_partkey": list(range(200)),
            "p_name": [f"green {i}" if i % 20 == 0 else "red" for i in range(200)],
        }
    )
    partsupp = bt.from_pydict(
        {
            "ps_partkey": [p for p in range(200) for _ in range(7)],
            "ps_suppkey": [s for _ in range(200) for s in range(7)],
            "ps_cost": [1.5] * 1400,
        }
    )
    return lineitem.join(
        part.filter(bt.col("p_name").str.contains("green")),
        left_on="l_partkey",
        right_on="p_partkey",
    ).join(partsupp, left_on=["l_partkey", "l_suppkey"], right_on=["ps_partkey", "ps_suppkey"])


def _joins_part_to_partsupp(plan) -> bool:
    return any(
        isinstance(n, Join) and {"p_partkey", "ps_partkey"} <= {*n.left_keys, *n.right_keys}
        for n in walk(plan)
    )


def _reordered(ds):
    ctx = OptimizerContext(
        config=active_config(),
        sources=ds._sources,
        hub=None,
        estimator=CardinalityEstimator(ds._sources, {}),
    )
    return reorder_joins(ds._plan, ctx)


def test_the_search_joins_part_to_partsupp_on_the_implied_key():
    assert _joins_part_to_partsupp(_reordered(_q9_shaped()))


def test_without_the_implied_edge_no_such_join_exists(monkeypatch):
    """The control: the join above is the implied edge's doing, not the written plan's."""
    monkeypatch.setattr(order, "_with_implied_edges", lambda edges, _leaves: edges)
    assert not _joins_part_to_partsupp(_reordered(_q9_shaped()))
