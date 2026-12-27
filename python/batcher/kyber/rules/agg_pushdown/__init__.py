"""Aggregate-through-join pushdown: pre-aggregate a join side to shrink its input.

`rules` holds the registered rules, in registration order; `gates` the cost gates they ask;
`reassociate` pre-aggregates a star's facts beneath its dimensions: for the aligned planner, and
as the `pre_aggregate_beneath_dimension` rule where the measures are the facts' alone.
`extreme_window` reads a join to a relation's own `min`/`max` as a window over that relation.
`single_row` groups before a cross join to a one-row relation, such as a scalar CTE.
"""

from __future__ import annotations

from batcher.kyber.rules.agg_pushdown.extreme_window import extreme_join_to_window
from batcher.kyber.rules.agg_pushdown.reassociate import (
    pre_aggregate_beneath_dimension,
    pre_aggregate_facts,
)
from batcher.kyber.rules.agg_pushdown.rules import (
    count_distinct_to_distinct_count,
    eager_aggregation,
    pre_aggregate_join_measures,
    pre_aggregation_through_join,
    pre_aggregation_through_reordered_join,
)
from batcher.kyber.rules.agg_pushdown.single_row import aggregate_before_single_row_cross_join

__all__ = [
    "aggregate_before_single_row_cross_join",
    "count_distinct_to_distinct_count",
    "eager_aggregation",
    "extreme_join_to_window",
    "pre_aggregate_beneath_dimension",
    "pre_aggregate_facts",
    "pre_aggregate_join_measures",
    "pre_aggregation_through_join",
    "pre_aggregation_through_reordered_join",
]
