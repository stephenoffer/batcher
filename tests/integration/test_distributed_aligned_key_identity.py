"""Two ways the aligned executor confused one thing for another, on a real two-worker cluster.

`dist.executors.aligned` runs a join one key range at a time over tables stored in key
order. Both defects here passed every in-process check that existed, returned plausible rows
with no error, and showed only as a result DuckDB disagreed with:

* **Two columns of one table in one key class.** `e.e_mgr = m.e_id` over two reads of one
  table merges `(e, e_mgr)`, `(m, e_id)` and, through the twin rule, `(e, e_id)` and
  `(m, e_mgr)` into one class, and every scan of the table is cut on `e_id`. The join was
  still taken as on the key, so an employee and a manager in different units never met: the
  inner join dropped them and the left join returned them unmatched.
* **Two in-memory tables of one shape named as one.** An in-memory source's `identity()` is
  its schema and row count, and a cut's signature named its tables by it. A fact table
  joined to two different lookups of one shape, in symmetric branches, handed the second
  branch the first branch's result.

The fixture is far smaller than a unit, so the driver is told to cut it as finely as a large
input (`SMALL_UNIT_BYTES`), as `tests/differential/test_diff_aligned_execution.py` does: on
one unit every row meets every other and neither defect can show. Each defect test is paired
with a control proving the run it makes really is split, and the module carries the control
`.claude/rules/testing.md` asks of a distributed-equivalence test: one known to diverge.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query
from _ray_cluster import ray_session_fixture
from batcher import col, lit

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

_WORKERS = 2
_FILES = 4

_ray_session = ray_session_fixture(4)


@pytest.fixture(autouse=True)
def _fine_units(monkeypatch):
    """Cut this small fixture into several units, as a large input is (planned on the driver)."""
    from batcher.dist.executors.aligned import units

    monkeypatch.setattr(units, "SMALL_UNIT_BYTES", 1)


@pytest.fixture(scope="module")
def tables(cluster_scratch) -> dict[str, str]:
    """`emp` in `e_id` order and `facts` in `k` order, several files each."""
    emp, facts = cluster_scratch("aligned_identity_emp"), cluster_scratch("aligned_identity_facts")
    for part in range(_FILES):
        ids = list(range(part * 500, (part + 1) * 500))
        # Each employee's manager is in the upper half of the table or past its end, so
        # most pairs sit in different files and a left join keeps some rows unmatched.
        pq.write_table(
            pa.table({"e_id": ids, "e_mgr": [i // 2 + 1500 for i in ids], "e_pay": ids}),
            emp / f"p{part}.parquet",
        )
        ks = list(range(part * 3_000, (part + 1) * 3_000))
        pq.write_table(
            pa.table({"k": ks, "g": [k % 17 for k in ks], "v": [float(k % 11) for k in ks]}),
            facts / f"p{part}.parquet",
        )
    return {"emp": str(emp), "facts": str(facts)}


def _duck(tables: dict[str, str], query: str, **extra: pa.Table):
    import duckdb

    con = duckdb.connect()
    for name, path in tables.items():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}/*.parquet')")
    for name, table in extra.items():
        con.register(name, table)
    return con.sql(query)


def _rows(table: pa.Table) -> list[tuple]:
    names = sorted(table.column_names)
    data = table.to_pydict()
    return sorted(tuple(data[n][i] for n in names) for i in range(table.num_rows))


def _spy(monkeypatch, name: str) -> list:
    """Record what the driver's `aligned.run.<name>` returns, or the cut it ran."""
    from batcher.dist.executors.aligned import run as aligned_run

    seen: list = []
    real = getattr(aligned_run, name)

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out if name == "plan_units" else args[0])
        return out

    monkeypatch.setattr(aligned_run, name, spy)
    return seen


@pytest.mark.parametrize("how", ["inner", "left"])
def test_a_self_join_on_two_columns_matches_duckdb(tables, how):
    e, m = bt.read.parquet(tables["emp"]), bt.read.parquet(tables["emp"])
    ds = e.join(m, left_on="e_mgr", right_on="e_id", how=how, suffix="_m").select(
        "e_id", "e_mgr", mgr_pay=col("e_pay_m")
    )
    query = (
        f"SELECT e.e_id, e.e_mgr, m.e_pay AS mgr_pay FROM emp e {how.upper()} JOIN emp m "
        "ON e.e_mgr = m.e_id"
    )
    distributed = ds.collect(distributed=True, num_workers=_WORKERS)
    assert_same_for_query(distributed, _duck(tables, query), query)
    assert _rows(distributed) == _rows(ds.collect(distributed=False))


def test_a_self_join_on_one_column_runs_aligned_in_several_units(tables, monkeypatch):
    """The control: the aligned executor takes this self-join, split, and gets it right."""
    units = _spy(monkeypatch, "plan_units")
    e = bt.read.parquet(tables["emp"])
    m = bt.read.parquet(tables["emp"]).filter(col("e_pay") % 3 == 0)
    ds = e.join(m, on="e_id", suffix="_m").group_by("e_mgr").agg(n=bt.count())
    query = (
        "SELECT e.e_mgr, count(*) AS n FROM emp e JOIN emp m ON e.e_id = m.e_id "
        "WHERE m.e_pay % 3 = 0 GROUP BY e.e_mgr"
    )
    assert_same_for_query(
        ds.collect(distributed=True, num_workers=_WORKERS), _duck(tables, query), query
    )
    assert units and all(u is not None and len(u) > 1 for u in units), units


def _lookup(first_key: int, weight: float) -> pa.Table:
    keys = list(range(first_key, 12_000, 40))
    return pa.table({"k": keys, "w": [weight] * len(keys)})


def _branch(tables, lookup: bt.Dataset, tag: str) -> bt.Dataset:
    return (
        bt.read.parquet(tables["facts"])
        .join(lookup, on="k")
        .group_by("g")
        .agg(s=(col("v") * col("w")).sum(), n=bt.count())
        .with_columns(src=lit(tag))
    )


_BRANCHES = (
    "SELECT g, sum(v * w) AS s, count(*) AS n, '{tag}' AS src FROM facts "
    "JOIN {lookup} USING (k) GROUP BY g"
)


def test_two_lookups_of_one_shape_match_duckdb(tables, monkeypatch):
    cuts = _spy(monkeypatch, "run_cut")
    a, b = _lookup(0, 1.0), _lookup(20, 2.0)
    assert a.schema == b.schema and a.num_rows == b.num_rows  # the collision this is about
    ds = _branch(tables, bt.from_arrow(a), "a").union(_branch(tables, bt.from_arrow(b), "b"))
    query = " UNION ALL ".join(
        _BRANCHES.format(tag=t, lookup=n) for t, n in (("a", "la"), ("b", "lb"))
    )
    distributed = ds.collect(distributed=True, num_workers=_WORKERS)
    assert_same_for_query(distributed, _duck(tables, query, la=a, lb=b), query)
    assert _rows(distributed) == _rows(ds.collect(distributed=False))
    assert len(cuts) == 2, "each branch is its own computation, and the aligned executor ran it"


def test_one_lookup_read_by_two_branches_is_computed_once(tables, monkeypatch):
    """The control: a computation genuinely repeated over one table still runs once."""
    cuts = _spy(monkeypatch, "run_cut")
    a = _lookup(0, 1.0)
    lookup = bt.from_arrow(a)
    ds = _branch(tables, lookup, "a").union(_branch(tables, lookup, "b"))
    query = " UNION ALL ".join(_BRANCHES.format(tag=t, lookup="la") for t in ("a", "b"))
    assert_same_for_query(
        ds.collect(distributed=True, num_workers=_WORKERS), _duck(tables, query, la=a), query
    )
    assert len(cuts) == 1


def test_an_unordered_limit_diverges_so_the_cluster_is_really_used(tables):
    """The control known to diverge (`.claude/rules/python-control-plane.md`).

    `LIMIT 3` over an unordered `group_by` keeps whichever groups the hash table walks first,
    which differs between one node and two workers. Were the two-worker collects above
    quietly running single-node, this would agree; it must not. The bounds that still hold
    are checked too: the count is exact and every row is a row of the unlimited answer.
    """
    grouped = bt.read.parquet(tables["facts"]).group_by("g").agg(n=bt.count())
    single = grouped.limit(3).collect(distributed=False)
    distributed = grouped.limit(3).collect(distributed=True, num_workers=_WORKERS)
    assert distributed.num_rows == single.num_rows == 3
    assert set(_rows(distributed)) <= set(_rows(grouped.collect(distributed=False)))
    assert _rows(distributed) != _rows(single), "two workers chose the groups one node did"
