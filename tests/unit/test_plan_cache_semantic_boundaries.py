"""A cached plan is never reused across a change that alters what the plan means.

Review action KY05. `kyber.plan_cache` sorts the key's inputs into result-changing,
proof-changing and cost-only; these tests change one input of the first two kinds at a time:
a rewritten file's version, schema or timestamp zone, a different principal or policy, and a
redefined function. The cost-only kind, jitter that must keep hitting, is held by
`test_plan_cache.py::test_the_bucketed_fingerprint_absorbs_drift_but_not_a_real_move` and
`::test_a_warm_query_does_not_move_its_own_cache_key`.

Each test first settles the query until a rebuilt copy is served from the memo -- the
positive control, without which a re-plan after the change would be vacuous -- then changes
one input and requires both a new memo key and the rows the same query returns with the memo
disabled.
"""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher.config import option_context
from batcher.governance import MatchesAttribute
from batcher.kyber.plan_cache import memo
from batcher.plan.logical.base import memoize_by_content

pytestmark = pytest.mark.unit

_NOON_UTC = [dt.datetime(2024, 1, 2, 2, 0), dt.datetime(2024, 1, 2, 12, 0)]

#: Per boundary: the file before, the file after, and a query whose plan reads the change.
_REWRITES = {
    # The old footer proves `x > 5` false of every row; the new file's rows all satisfy it.
    "version": (
        pa.table({"x": [1, 2, 3]}),
        pa.table({"x": [10, 20, 30, 40]}),
        lambda ds: ds.filter(col("x") > 5),
    ),
    "schema": (
        pa.table({"x": [1, 2, 3]}),
        pa.table({"x": ["1", "2", "30"]}),
        lambda ds: ds.filter(col("x").cast("string") == "30"),
    ),
    # The same instants, naive and then zoned: 02:00 UTC is the previous day in New York, and
    # a date cast's rewrite to a timestamp range holds only for the naive column.
    "timezone": (
        pa.table({"ts": pa.array(_NOON_UTC, pa.timestamp("us"))}),
        pa.table({"ts": pa.array(_NOON_UTC, pa.timestamp("us", tz="America/New_York"))}),
        lambda ds: ds.filter(col("ts").cast("date") == dt.date(2024, 1, 2)),
    ),
}


def _rows(table: pa.Table) -> list[str]:
    return sorted(map(str, table.to_pylist()))


def _settle(build) -> None:
    """Run `build()` until a rebuilt copy is served from the memo; fail if it never is."""
    for _ in range(8):
        misses = memo.misses()
        build().collect()
        if memo.misses() == misses:
            return
    pytest.fail("the query was never served from the plan memo, so a re-plan proves nothing")


def _uncached(build) -> pa.Table:
    with option_context("optimizer.plan_cache_entries", 0):
        return build().collect()


@pytest.fixture(autouse=True)
def _fresh_memo():
    memo.clear()
    yield
    memo.clear()


@pytest.mark.parametrize("boundary", sorted(_REWRITES))
def test_a_rewritten_path_is_planned_again(tmp_path, boundary):
    before, after, query = _REWRITES[boundary]
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(before, path)

    def build():
        return query(bt.read.parquet(path))

    _settle(build)
    pq.write_table(after, path)  # an external writer: nothing in Batcher is told
    keys = set(memo._CACHE)
    got = build().collect()
    assert set(memo._CACHE) - keys, f"the {boundary} change was served the old plan's key"
    assert _rows(got) == _rows(_uncached(build))


@pytest.mark.parametrize("change", ["principal", "policy"])
def test_a_different_policy_is_planned_again(tmp_path, change):
    path = str(tmp_path / "customers.parquet")
    pq.write_table(pa.table({"id": [1, 2, 3, 4], "region": ["EU", "EU", "US", "US"]}), path)
    scoped = bt.SecurityCatalog().filter_rows(
        path, MatchesAttribute("region", "region"), name="region_scope"
    )
    eu = bt.Principal("ana", roles=["analyst"], attrs={"region": "EU"})
    catalog, principal = scoped, eu

    def build():
        with bt.security(catalog, principal):
            ds = bt.read.parquet(path)
        return ds.filter(col("id") > 0).select("id", "region")

    _settle(build)
    if change == "principal":
        principal = bt.Principal("bob", roles=["analyst"], attrs={"region": "US"})
        expected = [3, 4]
    else:
        catalog = bt.SecurityCatalog().mask_column(path, "region", lambda c: bt.mask(c))
        expected = [1, 2, 3, 4]
    keys = set(memo._CACHE)
    got = build().collect()
    assert set(memo._CACHE) - keys, f"a {change} change was served the old plan's key"
    assert sorted(got.column("id").to_pylist()) == expected
    assert _rows(got) == _rows(_uncached(build))
    if change == "policy":
        assert "EU" not in got.column("region").to_pylist(), "the new mask was not applied"


def test_a_redefined_function_runs_as_defined_and_never_enters_the_memo():
    session = bt.Session()
    t = bt.from_pydict({"x": [1, 2, 3]})
    for k in (2, 3):
        session.register_function("scale", lambda a, k=k: pc.multiply(a, k), result_type="int64")
        keys = set(memo._CACHE)
        got = session.sql("SELECT scale(x) AS y FROM t", {"t": t}).to_pydict()["y"]
        assert got == [k, 2 * k, 3 * k]
        assert set(memo._CACHE) == keys, "a plan holding a user function entered the memo"
    keys = set(memo._CACHE)  # the positive control: the same session's relational query does
    session.sql("SELECT x FROM t WHERE x > 1", {"t": t}).collect()
    assert set(memo._CACHE) - keys


def test_an_opaque_plan_is_not_memoized_by_its_address():
    """Its content key is an address CPython reuses once the plan is freed."""
    t = bt.from_pydict({"x": [1]})
    calls: list[int] = []

    def count(_plan):
        calls.append(1)
        return ()

    opaque = t.map_batches(lambda b: b)._plan
    memoize_by_content(opaque, "ky05_probe_opaque", count)
    memoize_by_content(opaque, "ky05_probe_opaque", count)
    assert len(calls) == 2
    calls.clear()
    relational = t.filter(col("x") > 0)._plan  # the positive control: this one is memoized
    memoize_by_content(relational, "ky05_probe_relational", count)
    memoize_by_content(relational, "ky05_probe_relational", count)
    assert len(calls) == 1
