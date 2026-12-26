"""An integer-keyed ASOF join at a size that takes its parallel path, held to DuckDB.

`join_asof` with an integer, temporal or float `on` key runs a dedicated kernel
(`bc_runtime::join::asof`): each side's `(by, on, row)` tuples are put in key order by a
parallel counting sort and the two are merged. The small fixtures elsewhere fit in
one row range of that sort, so they never exercise what makes it parallel -- several ranges
reserving disjoint slices of each group, and the merge starting each chunk of probes partway
into the right side. These fixtures are tens of thousands of rows, past the sort's range
threshold, and are built to stress the places such a kernel goes wrong:

* a left side **not** in `on` order, so groups must be sorted after the counting pass;
* duplicate `(by, on)` pairs on the right, where the tie must go to the same row DuckDB picks;
* nulls in both `by` and `on` on both sides, which must match nothing;
* `by` groups present on one side only;
* a dense `by` range (counting sort) and a sparse one (comparison sort).

Every left row carries a unique `rid`. The matched right row is identified by its own unique
`rid`, so a wrong match cannot hide behind an equal payload.
"""

from __future__ import annotations

import random
from datetime import timedelta

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import batcher as bt
from _harness import assert_same, assert_tables_equal

pytestmark = pytest.mark.differential

_LEFT_ROWS = 60_000
_RIGHT_ROWS = 45_000


def _sides(seed: int, by_scale: int, ordered_left: bool) -> tuple[pa.Table, pa.Table]:
    rng = random.Random(seed)

    def maybe(v, p=0.03):
        return None if rng.random() < p else v

    # 700 groups on the left, 650 on the right with an offset: some groups exist on one side.
    l_by = [maybe(rng.randrange(700) * by_scale) for _ in range(_LEFT_ROWS)]
    l_t = [maybe(rng.randrange(5_000)) for _ in range(_LEFT_ROWS)]
    if ordered_left:
        l_t = sorted(t for t in l_t if t is not None) + [None] * sum(t is None for t in l_t)
    # Right times come from a narrow range so (by, t) pairs repeat: ties are the point.
    r_by = [maybe((rng.randrange(650) + 30) * by_scale) for _ in range(_RIGHT_ROWS)]
    r_t = [maybe(rng.randrange(1_500) * 3) for _ in range(_RIGHT_ROWS)]
    left = pa.table(
        {
            "rid": pa.array(range(_LEFT_ROWS), pa.int64()),
            "g": pa.array(l_by, pa.int64()),
            "t": pa.array(l_t, pa.int64()),
        }
    )
    right = pa.table(
        {
            "g": pa.array(r_by, pa.int64()),
            "t": pa.array(r_t, pa.int64()),
            "rrid": pa.array(range(_RIGHT_ROWS), pa.int64()),
        }
    )
    return left, right


_SHAPES = {
    "dense_ordered": (11, 1, True),
    "dense_unordered": (12, 1, False),
    "sparse_unordered": (13, 1_000_003_007, False),
}


@pytest.fixture(scope="module", params=sorted(_SHAPES))
def sides(request) -> tuple[pa.Table, pa.Table]:
    return _sides(*_SHAPES[request.param])


def _duck_asof(duck, left, right, op: str):
    duck.register("l", left)
    duck.register("r", right)
    # DuckDB breaks a tie between equal right keys arbitrarily, so the oracle names the row
    # Batcher must pick -- the first of the tied rows in input order for a forward match, the
    # last for a backward one (the general kernel's stable order) -- by joining back on the
    # matched key and taking the extreme `rrid`.
    agg = "min" if op == "<=" else "max"
    return duck.sql(
        f"""
        WITH m AS (
            SELECT l.rid, l.g, l.t, r.t AS rt FROM l ASOF LEFT JOIN r
            ON l.g = r.g AND l.t {op} r.t
        )
        SELECT m.rid, m.g, m.t, (SELECT {agg}(r.rrid) FROM r WHERE r.g = m.g AND r.t = m.rt)
            AS rrid
        FROM m
        """
    )


@pytest.mark.parametrize("direction, op", [("backward", ">="), ("forward", "<=")])
def test_a_large_integer_asof_matches_duckdb(duck, sides, direction, op):
    left, right = sides
    out = (
        bt.from_arrow(left)
        .join_asof(bt.from_arrow(right), on="t", by="g", direction=direction)
        .select("rid", "g", "t", "rrid")
        .collect()
    )
    assert out.num_rows == _LEFT_ROWS
    assert_same(out, _duck_asof(duck, left, right, op))


def test_strict_matching_at_scale_matches_duckdb(duck, sides):
    """`allow_exact_matches=False` is DuckDB's strict `>`."""
    left, right = sides
    out = (
        bt.from_arrow(left)
        .join_asof(bt.from_arrow(right), on="t", by="g", allow_exact_matches=False)
        .select("rid", "g", "t", "rrid")
        .collect()
    )
    assert_same(out, _duck_asof(duck, left, right, ">"))


def test_some_rows_match_and_some_do_not(sides):
    """A control: the fixtures must exercise both outcomes, or the comparisons prove little."""
    left, right = sides
    out = bt.from_arrow(left).join_asof(bt.from_arrow(right), on="t", by="g").collect()
    matched = out.num_rows - out.column("rrid").null_count
    assert 0 < matched < out.num_rows


def _by_rid(table: pa.Table) -> pa.Table:
    return table.sort_by([("rid", "ascending")])


@pytest.mark.parametrize("mode", ["iter_batches", "spill"])
def test_streamed_and_spilled_paths_agree_at_scale(sides, mode):
    left, right = sides
    ds = bt.from_arrow(left).join_asof(bt.from_arrow(right), on="t", by="g")
    if mode == "spill":
        got = ds.collect(spill=True, num_partitions=4)
    else:
        got = pa.Table.from_batches(list(ds.iter_batches()))
    assert_tables_equal(_by_rid(got), _by_rid(ds.collect()), ordered=True)


@pytest.mark.parametrize("n_left, n_right", [(0, 10), (10, 0), (1, 1), (0, 0)])
def test_tiny_and_empty_sides(duck, n_left, n_right):
    left, right = _sides(5, 1, True)
    left, right = left.slice(0, n_left), right.slice(0, n_right)
    out = (
        bt.from_arrow(left)
        .join_asof(bt.from_arrow(right), on="t", by="g")
        .select("rid", "g", "t", "rrid")
        .collect()
    )
    assert out.num_rows == n_left
    assert_same(out, _duck_asof(duck, left, right, ">="))


def _retyped(table: pa.Table, on: str, by: str) -> pa.Table:
    """The same rows with `t` as another time type and `g` as another key, or a pair of them."""
    t, g = table.column("t"), table.column("g")
    if on == "float":
        t = pc.divide(t.cast(pa.float64()), 4.0)
    elif on == "nanos":
        # 250 ns apart, so several readings share a microsecond.
        t = pc.multiply(t, 250).cast(pa.timestamp("ns"))
    table = table.set_column(table.schema.get_field_index("t"), "t", t)
    at = table.schema.get_field_index("g")
    if by == "string":
        names = [None if v is None else f"robot-{v}" for v in g.to_pylist()]
        return table.set_column(at, "g", pa.array(names))
    if by == "pair":
        halves = [(None, None) if v is None else (f"site-{v % 3}", v // 3) for v in g.to_pylist()]
        site, robot = zip(*halves, strict=True)
        table = table.set_column(at, "g", pa.array(site, pa.string()))
        return table.append_column("h", pa.array(robot, pa.int64()))
    return table


@pytest.mark.parametrize("by", ["int", "string", "pair"])
@pytest.mark.parametrize("on", ["int", "float", "nanos"])
@pytest.mark.parametrize("tolerance", [None, 2])
def test_nearest_matches_duckdb_for_every_key_type(duck, on, by, tolerance):
    """`nearest`, with and without a tolerance, over each kind of time and key.

    The oracle takes the closest right key on either side, an equal distance going backward,
    and names the row Batcher must pick among equal keys as `_duck_asof` does.
    """
    left, right = (_retyped(side, on, by) for side in _sides(12, 1, False))
    keys = ["g", "h"] if by == "pair" else ["g"]
    # `tolerance` counts steps of the original integer clock.
    step = {"int": 1, "float": 0.25, "nanos": 0.25}[on]
    limit = None if tolerance is None else tolerance * step
    if on == "nanos" and tolerance is not None:
        limit = timedelta(microseconds=1)  # four steps
    out = (
        bt.from_arrow(left)
        .join_asof(bt.from_arrow(right), on="t", by=keys, direction="nearest", tolerance=limit)
        .select("rid", "rrid")
        .collect()
    )
    clock = {"int": "t", "float": "CAST(t * 4 AS BIGINT)", "nanos": "epoch_ns(t) // 250"}[on]
    duck.register("lt", left)
    duck.register("rt", right)
    match = " AND ".join(f"l.{k} = r.{k}" for k in keys)
    reach = "TRUE" if limit is None else f"abs(o - c) <= {4 if on == 'nanos' else tolerance}"
    grouped = ", ".join(keys)
    expected = duck.sql(
        f"""
        WITH l AS (SELECT rid, {grouped}, {clock} AS c FROM lt),
             r AS (SELECT {grouped}, {clock} AS o, min(rrid) AS lo, max(rrid) AS hi
                   FROM rt WHERE t IS NOT NULL GROUP BY ALL),
             b AS (SELECT l.rid, c, r.o, r.hi FROM l ASOF LEFT JOIN r ON {match} AND l.c >= r.o),
             f AS (SELECT l.rid, r.o, r.lo FROM l ASOF LEFT JOIN r ON {match} AND l.c <= r.o),
             n AS (SELECT b.rid, c,
                          CASE WHEN b.o IS NULL OR f.o - c < c - b.o THEN f.o ELSE b.o END AS o,
                          CASE WHEN b.o IS NULL OR f.o - c < c - b.o THEN f.lo ELSE b.hi END AS j
                   FROM b JOIN f USING (rid))
        SELECT rid, CASE WHEN {reach} THEN j END AS rrid FROM n
        """
    )
    assert out.column("rrid").null_count < _LEFT_ROWS
    assert_same(out, expected)
