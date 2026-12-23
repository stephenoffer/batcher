"""A composite-key join's runtime filter tests the column the probe's own range says is selective.

A join on two key columns places one runtime filter, on one of them
(`bc_interp::stream::runtime_filter::choice`). This is TPC-DS q72's shape: a build side of 371
dates that fill their own range and 42,000 of 102,000 items, against a streamed Parquet probe
whose dates span 1,821 days. By its own range the date column keeps everything, so testing the
items looks better; against the probe's range, which the Parquet footers give, the dates keep a
fifth of the rows and the items two fifths. The build side is a filter over a table whose dates
span the probe's, so no plan-time range derived from the build table's statistics can do the
dates' work instead.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_FILES = 2
_ROWS_PER_FILE = 200_000
_ROW_GROUP = 50_000
_ITEMS = 102_000
_DAYS = 1_821
_BUILD_ROWS = 42_000
_BUILD_DAYS = 371

_QUERY = (
    "SELECT count(*) AS n, sum(length(inv_note)) AS w "
    "FROM inventory JOIN (SELECT cs_item, cs_date FROM cs WHERE cs_flag = 'Y') AS y "
    "ON inv_item = cs_item AND inv_date = cs_date"
)


def _inventory(part: int) -> pa.Table:
    rows = range(part * _ROWS_PER_FILE, (part + 1) * _ROWS_PER_FILE)
    return pa.table(
        {
            "inv_item": pa.array([1 + (i * 7_919) % _ITEMS for i in rows], pa.int64()),
            "inv_date": pa.array([1_000 + (i * 13) % _DAYS for i in rows], pa.int64()),
            # Wide enough that the read defers it behind the key test (`LateFilter`), so the
            # rows the key refutes never leave the scan.
            "inv_note": pa.array([f"note-{i:08d}-" + "x" * (40 + i % 17) for i in rows]),
        }
    )


def _catalog_sales() -> pa.Table:
    kept = range(_BUILD_ROWS)
    other = range(_BUILD_ROWS, 2 * _BUILD_ROWS)
    return pa.table(
        {
            "cs_item": pa.array(
                [1 + (i * 37) % _ITEMS for i in kept] + [1 + (i * 53) % _ITEMS for i in other],
                pa.int64(),
            ),
            "cs_date": pa.array(
                [1_000 + i % _BUILD_DAYS for i in kept] + [1_000 + (i * 7) % _DAYS for i in other],
                pa.int64(),
            ),
            "cs_flag": pa.array(["Y"] * _BUILD_ROWS + ["N"] * _BUILD_ROWS),
        }
    )


@pytest.fixture(scope="module")
def inventory_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("inventory_rf_composite")
    for part in range(_FILES):
        pq.write_table(_inventory(part), root / f"part-{part}.parquet", row_group_size=_ROW_GROUP)
    return root


def test_the_streamed_probe_is_filtered_on_its_dates(duck, inventory_dir, monkeypatch):
    import batcher.core as core
    from batcher.api.orchestration import chunked

    monkeypatch.setenv("BATCHER_RUNTIME_JOIN_FILTER", "force")
    monkeypatch.setattr(chunked, "units_worthy", lambda _bytes: True)
    seen: list[list[dict]] = []
    real = core.execute_local_parquet

    def spy(*args, **kwargs):
        out, ops, usage = real(*args, **kwargs)
        seen.append(ops)
        return out, ops, usage

    monkeypatch.setattr(core, "execute_local_parquet", spy)
    sales = _catalog_sales()
    session = bt.Session()
    session.register("inventory", bt.read.parquet(str(inventory_dir / "*.parquet")))
    session.register("cs", sales)
    got = session.sql(_QUERY).collect()
    duck.register("inventory", pq.read_table(inventory_dir))
    duck.register("cs", sales)
    assert_same_for_query(got, duck.sql(_QUERY), _QUERY)
    assert seen, "the query did not take the engine's row-group read"
    # The join's probe input, not the scan's output: the reader times its keyed read against a
    # plain one and may keep either per row group (`bc_io::LateFilter`), so what the scan emits
    # varies run to run, while the engine applies the same filter after the scan exactly.
    joins = [op for ops in seen for op in ops if op.get("kind") == "hash_join"]
    assert len(joins) == 1, joins
    total = _FILES * _ROWS_PER_FILE
    # The dates keep 371 of 1,821 days (81,504 rows), the items 42,000 of 102,000 (164,705).
    assert 0.1 * total < joins[0]["rows_in"] < 0.3 * total, joins
