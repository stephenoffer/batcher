"""Bug-hunt regression coverage for `Session` catalog + prepared-statement-cache correctness.

The prepared-statement cache reuses a built `Dataset` for a repeated query text against an
unchanged catalog. A stale entry surviving a catalog mutation would be a silent wrong answer
(an S1), so these pin the generation-bump invalidation and per-call-override paths, plus
session isolation and re-registration semantics.
"""

from __future__ import annotations

import datetime
import time

import pytest

import batcher as bt
from batcher._internal.errors import PlanError


@pytest.mark.unit
def test_reregister_invalidates_cached_plan() -> None:
    s = bt.Session()
    s.register("t", bt.from_pydict({"x": [1, 2, 3]}))
    assert s.sql("SELECT SUM(x) AS s FROM t").to_pydict() == {"s": [6]}
    # Re-registering the same name must invalidate the cached plan, not serve the old sum.
    s.register("t", bt.from_pydict({"x": [10, 20, 30]}))
    assert s.sql("SELECT SUM(x) AS s FROM t").to_pydict() == {"s": [60]}


@pytest.mark.unit
def test_per_call_override_does_not_poison_catalog_cache() -> None:
    s = bt.Session()
    s.register("t", bt.from_pydict({"x": [1, 2, 3]}))
    assert s.sql("SELECT SUM(x) AS s FROM t").to_pydict() == {"s": [6]}
    # A one-off per-call binding must not be cached under the catalog key...
    assert s.sql("SELECT SUM(x) AS s FROM t", t=bt.from_pydict({"x": [100]})).to_pydict() == {
        "s": [100]
    }
    # ...so the next catalog-only run still resolves the registered table.
    assert s.sql("SELECT SUM(x) AS s FROM t").to_pydict() == {"s": [6]}


@pytest.mark.unit
def test_drop_invalidates_and_sessions_are_isolated() -> None:
    s1, s2 = bt.Session(), bt.Session()
    s1.register("t", bt.from_pydict({"x": [1]}))
    assert "t" not in s2  # two sessions share no catalog
    s1.drop("t")
    with pytest.raises(PlanError):
        s1.table("t")


@pytest.mark.unit
def test_unregistered_table_raises_typed_error() -> None:
    s = bt.Session()
    with pytest.raises(PlanError):
        s.table("missing")


@pytest.mark.unit
def test_per_call_binding_is_cached_but_keyed_by_object_identity() -> None:
    """A repeated per-call binding may reuse its plan; a *different* object may not.

    `Dataset.sql()` always passes a per-call binding, so caching those is what makes the
    primary SQL entry point skip the sqlglot parse + AST translation. The danger is that
    two distinct datasets can be structurally identical — same schema, same row count, same
    plan shape — so anything short of an identity check would serve one query's plan for
    the other's data. That is a silent wrong answer, which is why this pins values, not
    just plan reuse.
    """
    s = bt.Session()
    a = bt.from_pydict({"x": [1, 2, 3]})
    b = bt.from_pydict({"x": [10, 20, 30]})  # same schema and shape as `a`
    q = "SELECT SUM(x) AS s FROM t"

    assert s.sql(q, t=a).to_pydict() == {"s": [6]}
    assert s.sql(q, t=a).to_pydict() == {"s": [6]}  # repeat: cache hit, same answer
    assert s.sql(q, t=b).to_pydict() == {"s": [60]}  # different object: must NOT reuse `a`
    assert s.sql(q, t=a).to_pydict() == {"s": [6]}  # and back again


@pytest.mark.unit
def test_dataset_sql_is_cached_per_dataset() -> None:
    """`ds.sql()` on two same-shaped datasets must not share a plan."""
    a = bt.from_pydict({"x": [1, 2, 3]})
    b = bt.from_pydict({"x": [10, 20, 30]})
    q = "SELECT SUM(x) AS s FROM self"
    assert a.sql(q).to_pydict() == {"s": [6]}
    assert b.sql(q).to_pydict() == {"s": [60]}
    assert a.sql(q).to_pydict() == {"s": [6]}


@pytest.mark.unit
def test_prepared_cache_is_bounded() -> None:
    """The cache pins its bound datasets alive, so it must evict rather than grow."""
    from batcher.api.sql_session import Session

    s = bt.Session()
    q = "SELECT SUM(x) AS s FROM t"
    for i in range(Session._PLAN_CACHE_MAX + 50):
        assert s.sql(q, t=bt.from_pydict({"x": [i]})).to_pydict() == {"s": [i]}
    assert len(s._plan_cache) <= Session._PLAN_CACHE_MAX


@pytest.mark.unit
def test_now_moves_between_two_calls_of_the_same_statement() -> None:
    """A repeated ``now()`` reads the clock again rather than replaying the cached instant.

    The plan folds the clock to a literal when it is built, so a cached plan answered every
    later call with the first call's timestamp: two calls 1.2 s apart returned the same one.
    """
    s = bt.Session()
    first = s.sql("SELECT now() AS n").to_pydict()["n"][0]
    time.sleep(0.01)
    second = s.sql("SELECT now() AS n").to_pydict()["n"][0]
    assert second > first, f"now() did not move: {first} then {second}"


@pytest.mark.unit
def test_now_is_one_instant_within_a_statement() -> None:
    """Rebuilding per call must not cost the per-statement constant SQL requires."""
    got = bt.Session().sql("SELECT now() AS a, current_timestamp AS b, now() AS c").to_pydict()
    assert got["a"] == got["b"] == got["c"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "query",
    [
        "SELECT now() AS v",
        "SELECT current_timestamp AS v",
        "SELECT localtimestamp AS v",
        "SELECT getdate() AS v",
        "SELECT current_date AS v",
        "SELECT today() AS v",
        "SELECT x FROM t WHERE d <= current_date",
        "WITH c AS (SELECT now() AS v) SELECT v FROM c",
    ],
)
def test_a_statement_reading_the_clock_is_never_served_from_the_cache(query: str) -> None:
    """Each call builds its own plan, so a date or time is read when the call is made.

    The cache hands back the very `Dataset` it stored, so identity is what tells a hit from
    a rebuild. The control shows the same check does see a hit, which keeps this from
    passing for a reason unrelated to the clock.
    """
    s = bt.Session()
    s.register("t", bt.from_pydict({"x": [1], "d": [datetime.date(2000, 1, 1)]}))
    assert s.sql("SELECT x FROM t") is s.sql("SELECT x FROM t"), "control: a plain query hits"
    assert s.sql(query) is not s.sql(query)


@pytest.mark.parametrize("query", ["SELECT now() AS v", "SELECT today() AS v"])
def test_a_clock_read_the_ast_check_misses_is_still_never_cached(monkeypatch, query: str) -> None:
    """The skip is decided where the clock is read, not only by recognizing its spellings.

    `reads_clock` lists AST shapes; a spelling it does not list still reaches the clock
    through `plan.functions.temporal`, which counts every read. Forcing the AST check to
    miss shows the count alone keeps the instant out of the cache.
    """
    from batcher._sql.parser.expressions import temporal

    monkeypatch.setattr(temporal, "reads_clock", lambda _ast: False)
    s = bt.Session()
    s.register("t", bt.from_pydict({"x": [1]}))
    assert s.sql("SELECT x FROM t") is s.sql("SELECT x FROM t"), "control: a plain query hits"
    assert s.sql(query) is not s.sql(query)


@pytest.mark.parametrize(
    ("query", "shared"),
    [
        ("EXPLAIN SELECT x FROM t", False),
        ("EXPLAIN INSERT INTO t SELECT 1", True),
        ("EXPLAIN ANALYZE INSERT INTO t SELECT 1", True),
        ("EXPLAIN SET threads = 4", True),
    ],
)
def test_an_explain_is_classified_by_what_it_explains(query: str, shared: bool) -> None:
    """A governed server lets EXPLAIN through only when the statement it explains is."""
    from batcher.api.sql_session.statements import shared_state_change

    s = bt.Session()
    s.register("t", bt.from_pydict({"x": [1]}))
    assert (shared_state_change(s, query) is not None) is shared
