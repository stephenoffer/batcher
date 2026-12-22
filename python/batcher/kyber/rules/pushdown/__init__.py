"""Predicate pushdown: the rules that place a filter as early as it can run.

`predicates` holds the rules, in registration order; `constraints` holds the column trace
they consult to mirror a constant across a join key.
"""

from __future__ import annotations

from batcher.kyber.rules.pushdown.predicates import (
    derive_join_keys,
    infer_join_predicate_from_constant_key,
    infer_join_predicates,
    push_filter_through_aggregate,
    push_filter_through_sort,
    push_filter_through_window,
    push_semijoin_through_join,
    rewrite_predicate,
)

__all__ = [
    "derive_join_keys",
    "infer_join_predicate_from_constant_key",
    "infer_join_predicates",
    "push_filter_through_aggregate",
    "push_filter_through_sort",
    "push_filter_through_window",
    "push_semijoin_through_join",
    "rewrite_predicate",
]
