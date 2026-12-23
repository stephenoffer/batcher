"""An out-of-core breaker stops re-splitting a bucket that splitting does not divide.

Review action MM04. A bucket over the memory envelope is re-split before it is read, up to
`GRACE_DEPTH` levels. A bucket one key holds lands in one piece however it is split, since
every row of a key must stay together, so each level re-read it, and the hash-split paths
rewrote it, for nothing: on the hot-key sort below the hot bucket was sampled at depths 0, 1
and 2 and never divided. Now a hash split that leaves one piece is retried once with a salt
no level uses (two keys can share a sub-bucket under one salt), and a bucket that stays in
one piece goes to the floor. A range split goes there at once: its boundaries come from the
bucket's own keys, so the piece it left whole would be cut the same way again.

The answers are checked as well as the split counts: the sort with an order-sensitive
comparison, and the join's semi and anti forms against DuckDB.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
import batcher.dist.spill_breakers.join as join_mod
import batcher.dist.spill_breakers.sort as sort_mod
from _harness import assert_same
from batcher.config import Config, config_context

pytestmark = pytest.mark.differential


def _tiny() -> Config:
    base = Config()
    return base.replace(memory=dataclasses.replace(base.memory, max_memory_bytes=1 << 20))


def test_a_hot_key_sort_goes_to_the_floor_after_one_undivided_split(monkeypatch):
    rng = np.random.default_rng(3)
    n = 60_000
    keys = np.where(rng.random(n) < 0.7, 42.0, rng.random(n))
    table = pa.table(
        {
            "k": pa.array(keys.tolist(), pa.float64()),
            "s": pa.array(["z" * (i % 2000) for i in range(n)], pa.large_string()),
        }
    )
    fruitless: list[int] = []
    real = sort_mod._range_regrace

    def spy(store, handle, key_name, nulls_first, descending, depth):
        subs = real(store, handle, key_name, nulls_first, descending, depth)
        if sum(s is not None for s in subs) <= 1:
            fruitless.append(depth)
        return subs

    monkeypatch.setattr(sort_mod, "_range_regrace", spy)
    with config_context(_tiny()):
        out = bt.from_arrow(table).sort("k").collect()
    assert fruitless == [0]
    assert out.column("k").to_pylist() == sorted(keys.tolist())


def _hot(rows: int, payload: int) -> pa.Table:
    """`rows` rows, nine in ten on key 7, each carrying `payload` bytes."""
    keys = [7 if i % 10 else i for i in range(rows)]
    return pa.table(
        {
            "k": pa.array(keys, pa.int64()),
            "p": pa.array(["x" * payload] * rows, pa.large_string()),
            "i": pa.array(range(rows), pa.int64()),
        }
    )


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_a_key_holding_nine_tenths_of_both_sides_joins_right_without_fruitless_splits(
    duck, monkeypatch, how
):
    # The payload stays in the output: projected away, it never reaches the join and the
    # buckets are too small to split. Semi and anti only: an inner or full join on a key
    # holding nine tenths of both sides is a cross product too large to hold here, and a
    # right side small enough to avoid one is built in memory and never bucketed.
    left, right = _hot(3_000, 600), _hot(300, 600).rename_columns(["k", "q", "j"])
    duck.register("l", left)
    duck.register("r", right)
    splits: list[tuple[str, int, int]] = []  # (side, depth, non-empty sub-buckets)
    real = join_mod._resplit_handle

    def spy(nat, store, handle, key_idx, salt, tag):
        subs = real(nat, store, handle, key_idx, salt, tag)
        if handle is not None:
            side, depth = re.fullmatch(r"j([lr])_d(\d+)r?", tag).groups()
            splits.append((side, int(depth), len(subs)))
        return subs

    monkeypatch.setattr(join_mod, "_resplit_handle", spy)
    with config_context(_tiny()):
        got = (
            bt.from_arrow(left)
            .join(bt.from_arrow(right), on="k", how=how)
            .select("i", "p")
            .collect()
        )
    assert_same(got, duck.sql(f"SELECT l.i, l.p FROM l {how.upper()} JOIN r USING (k)"))
    assert splits, "the pair was never re-split, so this checks nothing about the recursion"
    for side in "lr":  # a pair that stays in one piece is split at most twice (once retried)
        assert sum(1 for s, _, parts in splits if s == side and parts <= 1) <= 2
