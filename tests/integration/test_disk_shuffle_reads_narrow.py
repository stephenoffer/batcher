"""The disk shuffle of a window or a keyed distinct reads the columns the query uses.

It read, wrote and fetched every column of the table, and the projection above the operator
then dropped them. The shuffle key is not the first column here: a key found by its position in
the wide table names another column once the read is narrowed.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

import batcher as bt
from _ray_cluster import ray_session_fixture
from batcher.dist import execute_distributed
from batcher.dist.executors import keyed_shuffle
from batcher.dist.global_window import disk as global_window

pytestmark = pytest.mark.integration

WORKERS = 4
_ray_session = ray_session_fixture(WORKERS)


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    root = tmp_path_factory.mktemp("narrow")
    rng = np.random.default_rng(5)
    n = 8_000
    columns = {f"wide{i}": rng.integers(0, 9, n) for i in range(6)}
    columns |= {"k": rng.integers(0, 60, n), "v": rng.permutation(n)}
    whole = pa.table(columns)
    for i in range(4):
        pq.write_table(whole.slice(i * n // 4, n // 4), root / f"p{i}.parquet")
    return str(root)


_QUERIES = {
    "window": lambda ds: ds.with_columns(r=bt.col("v").rank().over("k", order_by="v")),
    "global window": lambda ds: ds.with_columns(r=bt.col("v").cum_sum().over(order_by="v")),
    "keyed distinct": lambda ds: ds.distinct(["k"]),
}


@pytest.mark.parametrize("where", [False, True], ids=["all rows", "filtered"])
@pytest.mark.parametrize("name", _QUERIES)
def test_only_the_columns_used_are_read(name, where, table, monkeypatch):
    ds = bt.read.parquet(table)
    ds = ds.filter(bt.col("wide0") > 3) if where else ds
    wide = _QUERIES[name](ds)
    out = ["k", "r"] if "window" in name else ["k"]
    read: list[list[str] | None] = []
    for module in (keyed_shuffle, global_window):
        real = module._partition_source

        def recorded(*args, _real=real, **kwargs):
            read.append(kwargs.get("projection"))
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, "_partition_source", recorded)

    query = wide.select(*out)
    got = execute_distributed(query._plan, query._sources, num_workers=WORKERS, transport="disk")
    want = query.collect(distributed=False)
    by = [(c, "ascending") for c in out]
    assert got.select(out).sort_by(by).combine_chunks() == want.sort_by(by).combine_chunks()
    assert read, "the query did not take the disk shuffle"
    allowed = {"k", "v"} | ({"wide0"} if where else set())
    assert all(cols is not None and set(cols) <= allowed for cols in read), read
