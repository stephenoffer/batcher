"""A dominant leading key is divided by the sort's second key, and stays in order.

A range partition keeps equal leading keys together, so a value holding half the rows put half
the relation on one reducer however many there were. A sort on one key can hand those rows out
by mapper, because they tie. A sort on more keys cannot: `ORDER BY supp_nation, cust_nation,
l_year` (TPC-H q7) came back with 1996 before 1995 when it did. It was left unsplit after that,
and stopped scaling. Cutting the dominant value again by the second key does neither.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("batcher._native", reason="native engine not built")

import batcher as bt
from batcher.dist.executors.partition_io import sort_split
from batcher.dist.executors.partition_io.ranges import sample_probs
from batcher.dist.executors.partition_io.sort_split import plan_sort_split, sample_partition

pytestmark = pytest.mark.unit

MAPPERS = 6
BUCKETS = 12


@pytest.fixture(autouse=True)
def nothing_learned(monkeypatch):
    monkeypatch.setattr(sort_split, "load_learned_grids", lambda *a, **k: None)
    monkeypatch.setattr(sort_split, "persist_grids", lambda *a, **k: None)


def _table(lead=None, rows=12_000, hot=0.5):
    rng = np.random.default_rng(11)
    k = rng.integers(0, 1000, rows)
    k[rng.random(rows) < hot] = 500
    then = rng.permutation(rows)
    nulls = rng.random(rows) < 0.1
    return pa.table(
        {
            "k": pa.array(k) if lead is None else pa.array([lead(int(v)) for v in k]),
            "t": pa.array(then, mask=nulls),
            "id": pa.array(range(rows)),
        }
    )


def _shuffle(table, *keys, **order):
    """Range-shuffle `table` over `MAPPERS` in one process; the reduced buckets in order."""
    ds = bt.from_arrow(table).sort(*keys, **order)
    node = ds._plan
    step = -(-table.num_rows // MAPPERS)
    parts = [table.slice(i, step).to_batches() for i in range(0, table.num_rows, step)]

    def sample(columns, ranges, within):
        probs = sample_probs(ranges, len(parts))
        return [sample_partition(p, columns[-1], probs, within) for p in parts]

    split, _learned = plan_sort_split(node, "{}", ds._sources[0], BUCKETS, sample)
    buckets = [[] for _ in range(split.n_physical)]
    for i, part in enumerate(parts):
        for r, rows in enumerate(split.divide(part, i, len(parts))):
            buckets[r].extend(rows)
    reduced = [
        bt.from_arrow(pa.Table.from_batches(b, schema=table.schema)).sort(*keys, **order).collect()
        for b in buckets
    ]
    if node.keys[0].descending:
        reduced.reverse()
    return split, reduced


@pytest.mark.parametrize("lead_desc", [False, True])
@pytest.mark.parametrize("then_desc", [False, True])
@pytest.mark.parametrize("nulls_first", [False, True])
@pytest.mark.parametrize("lead", [None, "v{:05d}".format], ids=["int", "text"])
def test_the_buckets_concatenate_to_the_sorted_relation(lead, lead_desc, then_desc, nulls_first):
    table = _table(lead)
    keys = ("k", "t", "id")
    order = {
        "descending": [lead_desc, then_desc, False],
        "nulls_first": [False, nulls_first, False],
    }
    split, reduced = _shuffle(table, *keys, **order)

    assert split.next_key is not None and split.next_key.key_name == "t"
    got = pa.concat_tables(reduced).to_pylist()
    assert got == bt.from_arrow(table).sort(*keys, **order).collect(distributed=False).to_pylist()
    # Half the rows share one leading value: unsplit, one bucket held all of them.
    assert max(t.num_rows for t in reduced) < table.num_rows / 4


def test_large_ids_that_share_a_double_stay_in_order():
    """One key, and no value dominates: a hundred ids that round to the same few doubles."""
    rng = np.random.default_rng(2)
    table = pa.table({"k": 10**18 + rng.integers(0, 100, 6_000)})
    split, reduced = _shuffle(table, "k")
    assert split.hot_bucket == -1
    keys = pa.concat_tables(reduced).column("k").to_pylist()
    assert keys == sorted(table.column("k").to_pylist())


def test_a_second_key_that_is_all_null_leaves_the_bucket_whole():
    table = _table().set_column(1, "t", pa.nulls(12_000, pa.int64()))
    split, reduced = _shuffle(table, "k", "t")
    assert split.next_key is None and split.hot_bucket == -1
    assert sum(t.num_rows for t in reduced) == table.num_rows


def test_a_computed_second_key_leaves_the_sort_unsplit():
    split, _reduced = _shuffle(_table(), "k", bt.col("t") * 2)
    assert split.hot_bucket == -1
