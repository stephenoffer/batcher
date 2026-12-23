"""Property: every execution route gives one query the same answer.

Batcher can run a query several ways: spelled as a `Dataset` chain or as SQL, planned by the
full optimizer or by none, run one-shot, staged adaptively, or spilled to disk. Each route is
checked against DuckDB in `tests/differential/`, but a route that disagrees with another
route on the same engine can pass every one of those checks: DuckDB's tolerances are wider
than a route-to-route difference needs to be, and a type DuckDB would reconcile anyway is a
type change a user sees. This module generates one data description, a random table and a
random `Query`, runs it down every route in `_routes.ROUTES`, and requires the same column
names, exactly the same Arrow types and the same multiset of rows, plus the same key
sequence wherever the query has an outermost ``ORDER BY``. The distributed route is the same
property with Ray, in ``test_prop_route_equivalence_distributed.py``.

A comparison that cannot fail tests nothing, so each route carries a planted defect
(`_routes.SEEDS`). The generator must reach every one, and each has a stored reduced case
that passes as written and is caught, on its own route alone, under its seed.

It began as the SQL-against-Dataset property (AP-497), which is its ``sql`` route.
"""

from __future__ import annotations

import pyarrow as pa
import pytest
from hypothesis import HealthCheck, find, given, settings
from hypothesis import strategies as st

pytest.importorskip("batcher._native", reason="native engine not built")

from _routes import ROUTES, SEEDS, Query, diverging, queries, table_of, tables

pytestmark = [pytest.mark.property]

_HC = [HealthCheck.too_slow, HealthCheck.data_too_large]


@settings(max_examples=80, deadline=None, suppress_health_check=_HC)
@given(tables(), queries())
def test_every_route_agrees(table: pa.Table, query: Query) -> None:
    assert diverging(table, query, ROUTES) == {}, query.sql


_NULL_ROW = {"k": [None], "i": [None], "f": [None], "s": [None]}

#: For each seeded route, the case its search shrank to, reduced by hand past where
#: Hypothesis stopped and re-checked under the seed.
REDUCED: dict[str, tuple[Query, dict[str, list]]] = {
    # `f != -1.5` keeps nothing; read as `f != -1` it keeps the row.
    "sql": (Query(("cmp", "f", "!=", -1.5), "distinct"), {**_NULL_ROW, "f": [-1.5]}),
    # `i = i` is NULL on a NULL `i`, so the filter keeps nothing; folded to TRUE it keeps it.
    "unoptimized": (Query(("self", "i"), "distinct"), _NULL_ROW),
    # An empty input stages an empty result, which the seed types null.
    "adaptive": (Query(("none",), "distinct"), {c: [] for c in _NULL_ROW}),
    # One output row, which the seeded spill drops. Two input rows, because over one the
    # plan is a bare `project`: an exact row count of 1 leaves no DISTINCT to spill.
    "spill": (Query(("none",), "distinct"), {c: [None, None] for c in _NULL_ROW}),
}


def test_every_route_has_a_seed_and_a_reduced_case() -> None:
    assert set(SEEDS) == set(REDUCED) == set(ROUTES) - {"dataset"}


@pytest.mark.parametrize("route", sorted(SEEDS))
def test_a_seeded_defect_is_caught_on_its_route_alone(route: str) -> None:
    query, columns = REDUCED[route]
    table = table_of(columns)
    assert diverging(table, query, ROUTES) == {}, "the reduced case must pass unseeded"
    with SEEDS[route]():
        flagged = diverging(table, query, ROUTES)
    assert set(flagged) == {route}, flagged


@pytest.mark.parametrize("route", sorted(SEEDS))
def test_the_generator_reaches_each_seeded_defect(route: str) -> None:
    """Hypothesis finds the seed from scratch, so the stored case is not the only one."""
    pair = {"dataset": ROUTES["dataset"], route: ROUTES[route]}
    budget = settings(max_examples=400, deadline=None, database=None, suppress_health_check=_HC)
    with SEEDS[route]():
        # `find` raises `NoSuchExample` when the budget runs out without a divergence.
        table, query = find(
            st.tuples(tables(), queries()),
            lambda case: bool(diverging(case[0], case[1], pair)),
            settings=budget,
        )
        assert set(diverging(table, query, pair)) == {route}
