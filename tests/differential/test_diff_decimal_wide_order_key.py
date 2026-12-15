"""A ``DECIMAL(38, 18)`` order key whose magnitudes differ between batches, vs DuckDB.

Every fast sort path narrows a decimal key to its unscaled ``i64`` integers. That decision
used to read the values, so at a precision above 18 a batch whose values all fit got an
``Int64`` key while a batch holding a value past ``i64::MAX`` once scaled kept its
``Decimal128`` key. The consumers combine keys across batches: the parallel top-N
concatenates them and raised, the spilling merge encodes every run with the converter built
from the first one and raised, and an ordered ``array_agg`` compares encoded keys from
different morsels byte for byte and returned every list misordered without an error.

The fixture puts every key below 9.22 in the first half of the rows and every key at or above
10 in the second, so whole morsels fall on each side of the line, and it is larger than
``MIN_ROWS_TO_SHARD`` so the parallel paths shard. Keys are unique, so every ordering has one
answer, and every comparison here is order-sensitive: rows through ``assert_same_ordered``,
lists as a ``{group: list}`` map compared with ``==``.
"""

from __future__ import annotations

import decimal
import random

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same_ordered
from batcher import col

pytestmark = pytest.mark.differential

_HALF = 120_000
_GROUPS = 7


def _table() -> pa.Table:
    """Shuffled unique keys: ``[0, 1.2)`` in the first half, ``[10, 11.2)`` in the second."""
    rng = random.Random(11)
    small, large = list(range(_HALF)), list(range(_HALF))
    rng.shuffle(small)
    rng.shuffle(large)
    step = decimal.Decimal("0.00001")
    keys = [i * step for i in small] + [10 + i * step for i in large]
    ids = list(range(2 * _HALF))
    table = pa.table(
        {
            "d": pa.array(keys, pa.decimal128(38, 18)),
            "id": pa.array(ids, pa.int64()),
            "g": pa.array([i % _GROUPS for i in ids], pa.int64()),
        }
    )
    return pa.Table.from_batches(table.to_batches(max_chunksize=20_000))


T = _table()

#: How each execution path turns a dataset into a table.
PATHS = {
    "collect": lambda ds: ds.collect(),
    "spill_forced": lambda ds: ds.collect(spill=True, num_partitions=3),
    "iter_batches": lambda ds: pa.Table.from_batches(list(ds.iter_batches())),
}


@pytest.fixture
def duck_t(duck):
    duck.register("t", T)
    return duck


def _direction(descending: bool) -> str:
    return "DESC" if descending else "ASC"


def test_the_fixture_straddles_the_i64_line():
    """Positive control: each half spans several morsels on its own side of ``i64::MAX``."""
    limit = decimal.Decimal(2**63 - 1).scaleb(-18)
    first, second = T.slice(0, _HALF).column("d"), T.slice(_HALF).column("d")
    assert max(first.to_pylist()) < limit <= min(second.to_pylist())
    keys = T.column("d").to_pylist()
    assert keys != sorted(keys), "the input must not already be in key order"


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("descending", [False, True])
def test_top_n_matches_duckdb(duck_t, descending, path):
    got = PATHS[path](bt.from_arrow(T).sort("d", descending=descending).limit(5))
    want = duck_t.sql(f"SELECT d, id, g FROM t ORDER BY d {_direction(descending)} LIMIT 5")
    assert_same_ordered(got, want)


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("descending", [False, True])
def test_full_sort_matches_duckdb(duck_t, descending, path):
    got = PATHS[path](bt.from_arrow(T).sort("d", descending=descending))
    want = duck_t.sql(f"SELECT d, id, g FROM t ORDER BY d {_direction(descending)}")
    assert got.num_rows == 2 * _HALF
    assert_same_ordered(got, want)


def _lists(table: pa.Table) -> dict:
    """``{group: list}`` from a result, so each list is compared as the sequence it is."""
    return dict(zip(table.column("g").to_pylist(), table.column("xs").to_pylist(), strict=True))


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("descending", [False, True])
def test_ordered_array_agg_matches_duckdb(duck_t, descending, path):
    agg = col("id").array_agg(order_by="d", descending=descending)
    got = PATHS[path](bt.from_arrow(T).group_by("g").agg(xs=agg))
    want = duck_t.sql(
        f"SELECT g, array_agg(id ORDER BY d {_direction(descending)}) AS xs FROM t GROUP BY g"
    ).to_arrow_table()
    assert len(_lists(want)) == _GROUPS
    assert _lists(got) == _lists(want)
