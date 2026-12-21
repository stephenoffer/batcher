"""A two-key join to a side read as unique, priced by containment, matches DuckDB.

TPC-DS q72 joins `inventory` to sales rows on (item, date), where the date comes through a
week join to a second copy of `date_dim`. The sales side reads as unique on that pair because
its key count is capped at its row count, and the estimator now prices the join by the share of
`inventory`'s keys that side holds rather than as every `inventory` row matching. That moves
the join order; these queries hold the answers to DuckDB whichever order is chosen, and check
the containment estimate was the one consulted.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import batcher as bt
from _harness import assert_same

pytestmark = pytest.mark.differential

_DAYS = 3 * 364


def _tables() -> dict[str, pa.Table]:
    # Weekly inventory snapshots over three years, three warehouses, 40 items.
    snapshots = [d for d in range(_DAYS) if d % 7 == 0]
    inventory = [(i, d, w) for i in range(40) for d in snapshots for w in range(3)]
    sales = [(n % 30, (n * 13) % _DAYS, n % 9) for n in range(4_000)]
    return {
        "date_dim": pa.table(
            {
                "d_date_sk": list(range(_DAYS)),
                "d_week_seq": [d // 7 for d in range(_DAYS)],
                "d_year": [2000 + d // 364 for d in range(_DAYS)],
            }
        ),
        "inventory": pa.table(
            {
                "inv_item_sk": [r[0] for r in inventory],
                "inv_date_sk": [r[1] for r in inventory],
                "inv_warehouse_sk": [r[2] for r in inventory],
                "inv_quantity_on_hand": [(r[0] * 7 + r[1] + r[2]) % 11 for r in inventory],
            }
        ),
        "sales": pa.table(
            {
                "s_item_sk": [r[0] for r in sales],
                "s_sold_date_sk": [r[1] for r in sales],
                "s_quantity": [r[2] for r in sales],
            }
        ),
    }


_WEEK_JOIN = """
SELECT s_item_sk, inv_warehouse_sk, d1.d_week_seq, count(*) AS n
FROM sales
JOIN date_dim d1 ON s_sold_date_sk = d1.d_date_sk
JOIN date_dim d2 ON d1.d_week_seq = d2.d_week_seq
JOIN inventory ON inv_item_sk = s_item_sk AND inv_date_sk = d2.d_date_sk
WHERE inv_quantity_on_hand < s_quantity AND d1.d_year = 2001
GROUP BY s_item_sk, inv_warehouse_sk, d1.d_week_seq
"""

# Both sides unique on the pair, and the unique side the larger: the join emits at most the
# smaller side's rows, which the former `max(|L|, |R|)` overstated.
_BOTH_UNIQUE = """
SELECT count(*) AS n, sum(inv_quantity_on_hand) AS q
FROM (SELECT DISTINCT s_item_sk, s_sold_date_sk FROM sales WHERE s_item_sk < 5) s
JOIN (SELECT DISTINCT inv_item_sk, inv_date_sk, inv_quantity_on_hand FROM inventory
      WHERE inv_warehouse_sk = 0) i
  ON inv_item_sk = s_item_sk AND inv_date_sk = s_sold_date_sk
"""


@pytest.fixture
def many_to_one(monkeypatch):
    """Every row count the containment estimate returned, None when it did not apply."""
    from batcher.kyber.stats import estimator

    seen: list[float | None] = []
    real = estimator._composite_many_to_one_rows

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out)
        return out

    monkeypatch.setattr(estimator, "_composite_many_to_one_rows", spy)
    return seen


@pytest.mark.parametrize("query", [_WEEK_JOIN, _BOTH_UNIQUE], ids=["week_join", "both_unique"])
def test_a_two_key_join_priced_by_containment_matches_duckdb(duck, many_to_one, query):
    session = bt.Session()
    for name, table in _tables().items():
        session.register(name, bt.from_arrow(table))
        duck.register(name, table)
    got = session.sql(query).collect()
    assert any(rows is not None for rows in many_to_one), "the containment estimate never applied"
    assert pc.sum(got.column("n")).as_py() > 0, "an empty join would agree with any order"
    assert_same(got, duck.sql(query))
