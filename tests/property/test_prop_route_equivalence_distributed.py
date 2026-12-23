"""Property: a distributed run gives one query the answer the single-node run does.

The distributed route of `test_prop_route_equivalence.py`, apart only because it needs Ray:
the same generated table and `Query`, run single-node (``distributed=False``) and across two
workers (``distributed=True, num_workers=2``). Two, because one worker computes what
single-node computes. The generator draws no ``LIMIT`` and no collecting aggregate, the
shapes where the two may legitimately keep different rows or element orders
(`.claude/rules/python-control-plane.md`), and floats are compared on a grid fine enough to
catch a wrong value and coarse enough to absorb reassociation.

Its seed, `_routes.seed_distributed`, loses a row in the driver's gather; the stored case
must pass as written and be caught under it.
"""

from __future__ import annotations

import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings

pytest.importorskip("batcher._native", reason="native engine not built")
pytest.importorskip("ray", reason="ray not installed")

from _routes import (
    DISTRIBUTED,
    ROUTES,
    Query,
    diverging,
    queries,
    seed_distributed,
    table_of,
    tables,
)

from _ray_cluster import ray_session_fixture

pytestmark = [pytest.mark.property, pytest.mark.integration]

_ray_session = ray_session_fixture(4)
_PAIR = {"dataset": ROUTES["dataset"], "distributed": DISTRIBUTED}


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(tables(), queries())
def test_distributed_agrees_with_single_node(table: pa.Table, query: Query) -> None:
    assert diverging(table, query, _PAIR) == {}, query.sql


def test_the_seeded_gather_defect_is_caught() -> None:
    query = Query(("none",), "group_agg", "count", "i")
    table = table_of({"k": [1, 2, None], "i": [1, None, 3], "f": [0.0] * 3, "s": ["a"] * 3})
    assert diverging(table, query, _PAIR) == {}, "the case must pass unseeded"
    with seed_distributed():
        assert set(diverging(table, query, _PAIR)) == {"distributed"}
