"""Which bindings of one shared Parquet source the engine reads itself (`chunked._filtered_alike`).

Bindings of one source go to the engine one read each only when they all push the same filter;
otherwise the control plane reads them once for all. The same filter is the same set of
conjuncts, in whatever order the planner wrote them, and no filter at all never qualifies,
since an unfiltered source read once per binding is decoded whole each time.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from batcher.api.orchestration.chunked import _filtered_alike

pytestmark = pytest.mark.unit


def _col(name: str) -> dict:
    return {"e": "col", "name": name}


def _eq(name: str, value: int) -> dict:
    return {
        "e": "binary",
        "op": "eq",
        "left": _col(name),
        "right": {"e": "lit", "value": {"int": value}},
    }


def _and(left: dict, right: dict) -> dict:
    return {"e": "binary", "op": "and", "left": left, "right": right}


def _alike(*predicates: dict | None) -> bool:
    shared = object()
    sources = [shared] * len(predicates) + [object()]
    opt = SimpleNamespace(
        source_predicates={i: p for i, p in enumerate(predicates) if p is not None}
    )
    return _filtered_alike(sources, opt, set(range(len(sources))), 0)


def test_the_same_conjuncts_in_another_order_are_one_filter():
    assert _alike(_and(_eq("a", 1), _eq("b", 2)), _and(_eq("b", 2), _eq("a", 1)))


def test_a_different_conjunct_is_a_different_filter():
    assert not _alike(_and(_eq("a", 1), _eq("b", 2)), _and(_eq("a", 1), _eq("b", 3)))


def test_no_filter_never_qualifies():
    assert not _alike(None, None)
    assert not _alike(_eq("a", 1), None)
