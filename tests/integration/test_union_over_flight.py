"""An aggregate over a UNION runs over the Flight shuffle, not only the disk one.

`union(distinct=True)`, `intersect`, `except_` and `union(...).group_by(...)` all reduce a union
of map-only branches through one shuffle. That shuffle used to be the disk one whatever the
transport, so on a multi-node cluster with no shared mount every one of them raised.

The branches filter differently and read different sources, so a partition mapped, or recomputed
after a loss, under another branch's sub-plan changes the answer.
"""

from __future__ import annotations

import dataclasses

import pyarrow as pa
import pytest

from _harness import assert_tables_equal

pytestmark = pytest.mark.integration

bt = pytest.importorskip("batcher")
pytest.importorskip("ray", reason="the distributed path needs Ray")

from batcher.config import active_config, config_context  # noqa: E402
from batcher.dist.executors.plan_analysis import shuffle_branches  # noqa: E402

WORKERS = 4
ROWS = 4_000


def _branch(tmp_path, name: str, offset: int):
    """Several Parquet files, so the branch has more partitions than one per worker."""
    where = tmp_path / name
    table = pa.table(
        {
            "k": pa.array([None if i % 97 == 0 else (i + offset) % 211 for i in range(ROWS)]),
            "v": pa.array([i + offset for i in range(ROWS)]),
        }
    )
    bt.from_arrow(table).repartition(num_files=6).write.parquet(str(where))
    return bt.read.parquet(str(where))


@pytest.fixture
def branches(tmp_path):
    left = _branch(tmp_path, "left", 0).filter(bt.col("v") % 2 == 0)
    right = _branch(tmp_path, "right", 100).filter(bt.col("v") % 3 == 0)
    return left, right


def _grouped(left, right):
    return left.union(right).group_by("k").agg(s=bt.col("v").sum(), n=bt.col("v").count())


SHAPES = {
    "grouped": _grouped,
    "distinct": lambda a, b: a.select("k").union(b.select("k"), distinct=True),
    "intersect": lambda a, b: a.intersect(b),
    "except": lambda a, b: a.except_(b),
    "distinct_then_grouped": lambda a, b: (
        a.union(b, distinct=True).group_by("k").agg(s=bt.col("v").sum())
    ),
    "intersect_counted": lambda a, b: a.intersect(b).agg(n=bt.count()),
    "grouped_then_aggregated": lambda a, b: _grouped(a, b).agg(
        groups=bt.count(), total=bt.col("s").sum()
    ),
    "in_memory_branch": lambda a, _b: _grouped(
        a, bt.from_pydict({"k": [1, 1, None, 999], "v": [5, 6, 7, 8]})
    ),
}


@pytest.fixture
def no_disk_shuffle(monkeypatch):
    """Fail if the disk shuffle runs: both transports return the same rows.

    The shared mount is hidden too, so on a real cluster this is the reported failure.
    """
    from batcher.dist import shuffle_io
    from batcher.dist.executors import aggregate

    def forbidden(*_a, **_k):
        raise AssertionError("the union was reduced through the disk shuffle")

    monkeypatch.setattr(aggregate, "_distributed_aggregate", forbidden)
    monkeypatch.setattr(shuffle_io, "shared_scratch_root", lambda: None)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_reduced_union_takes_flight(shape, branches, no_disk_shuffle):
    ds = SHAPES[shape](*branches)
    expected = ds.collect(distributed=False)
    assert expected.num_rows > 0
    got = ds.collect(distributed=True, num_workers=WORKERS, transport="flight")
    assert got.schema == expected.schema
    assert_tables_equal(got, expected)


@pytest.mark.parametrize("hook", ["_fault_inject", "_fault_inject_map"])
@pytest.mark.parametrize("fan_in", [2, 8], ids=["tree", "flat"])
def test_a_lost_worker_recomputes_each_branch_under_its_own_plan(hook, fan_in, branches):
    from batcher.dist.flight_aggregate import execute_aggregate_flight

    ds = _grouped(*branches)
    assert len(shuffle_branches(ds._plan.input)) == 2
    base = active_config()
    cfg = base.replace(flow_control=dataclasses.replace(base.flow_control, shuffle_fan_in=fan_in))
    with config_context(cfg):
        got = execute_aggregate_flight([], ds._plan, ds._sources, workers=WORKERS, **{hook: {1}})
    assert_tables_equal(got, ds.collect(distributed=False))
