"""A join input the other input's key range will cut is sized as the cut leaves it.

`runtime_join_filter` narrows each input of an inner join to the other's key range, but it runs
after `adaptive_build_side` has chosen the build, so the sizes compared were the unfiltered ones.
A dimension mostly outside the other side's range then read as its whole table and lost the
build to the other input: TPC-DS q59's weekly CTE, its sales summed by store and date beneath
the join to `date_dim`, built that aggregate and read `store_sales` into memory.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher.api.source_stats import collect_source_stats, column_bounds_needed
from batcher.kyber.optimizer import Optimizer

pytestmark = pytest.mark.unit

_ROWS, _DIM = 2_000, 20_000


def _decision(left: bt.Dataset, right: bt.Dataset):
    joined = left.join(right, on="k")
    stats = collect_source_stats(
        joined._sources, None, need_columns=column_bounds_needed(joined._plan)
    )
    _, decisions = Optimizer(sources=joined._sources, source_stats=stats).optimize_traced(
        joined._plan
    )
    return decisions[0]


def _left(keys: list[int]) -> bt.Dataset:
    return bt.from_arrow(pa.table({"k": pa.array(keys, pa.int64()), "v": pa.array(range(_ROWS))}))


def _dimension() -> bt.Dataset:
    return bt.from_arrow(
        pa.table({"k": pa.array(range(_DIM), pa.int64()), "w": pa.array(range(_DIM))})
    )


def test_a_dimension_the_other_range_cuts_stays_the_build() -> None:
    """2,000 rows over 200 keys against 20,000 dimension rows, 1% of them in that range."""
    decision = _decision(_left([10_000 + i % 200 for i in range(_ROWS)]), _dimension())
    assert decision.swapped is False


def test_control_the_same_sizes_over_the_whole_range_swap() -> None:
    """The left's keys now span the dimension, so nothing is cut and the smaller left builds."""
    decision = _decision(_left([(i * 10) % _DIM for i in range(_ROWS)]), _dimension())
    assert decision.swapped is True
