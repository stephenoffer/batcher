"""Two things several workers have to agree on, run on a cluster.

* The types a Python function returned, when an aggregate folds what each worker mapped.
* Where a key lives, when one shuffle on it follows another. The second may leave rows where they
  are only if it still brings every row of a key together.
"""

from __future__ import annotations

import dataclasses

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col

pytest.importorskip("ray", reason="distributed path requires ray")
pytest.importorskip("batcher._native", reason="native engine not built")
duckdb = pytest.importorskip("duckdb")

pytestmark = pytest.mark.integration

_FILES, _ROWS = 6, 5_000


@pytest.fixture(scope="module")
def table(cluster_scratch):
    """Six files; `v` is null in one row of one file and in every row of another."""
    directory = cluster_scratch("type_drift")
    for part in range(_FILES):
        ids = list(range(part * _ROWS, (part + 1) * _ROWS))
        values = [None if part == 4 or i == _ROWS else i % 1000 for i in ids]
        rows = {"k": [i * 7919 % 997 for i in ids], "v": pa.array(values, pa.int64())}
        pq.write_table(pa.table(rows), directory / f"p{part}.parquet")
    return directory


def _inferring(kind: str):
    """A function typing `v` the way pandas does: floats around a null, nothing for all nulls.

    Built inside a function so it is sent to the workers whole; they cannot import this module.
    `actors` returns it as a class, which runs on a pool of actors instead of tasks.
    """

    def as_inferred(batch):
        v = batch.column("v")
        if v.null_count == len(v):
            v = pa.nulls(len(v))
        elif v.null_count:
            v = pc.cast(v, pa.float64())
        return pa.record_batch({"k": batch.column("k"), "v": v})

    class Inferred:
        def __call__(self, batch):
            return as_inferred(batch)

    return Inferred if kind == "actors" else as_inferred


@pytest.mark.parametrize("kind", ["tasks", "actors"])
def test_workers_that_infer_different_types_agree_on_an_answer(table, kind):
    mapped = bt.read.parquet(str(table)).map_batches(_inferring(kind), batch_format="pyarrow")
    ds = mapped.group_by("k").agg(s=col("v").sum(), n=col("v").count(), lo=col("v").min())
    want = duckdb.sql(
        f"SELECT k, sum(v) AS s, count(v) AS n, min(v) AS lo FROM '{table}/*.parquet' GROUP BY k"
    )
    assert_same(ds.collect(distributed=True, num_workers=3), want)


@pytest.mark.parametrize("workers", [2, 3])
def test_chained_shuffles_on_one_key_match_duckdb(table, workers):
    """Joins of different sizes, a window and a group-by on `k`, each with its own bucket count."""
    fact = bt.read.parquet(str(table))
    per_key = fact.group_by("k").agg(m=bt.count())
    other = fact.filter(col("v") < 20).select("k", w=col("v"))
    ds = (
        fact.join(other, on="k")
        .join(per_key, on="k")
        .group_by("k")
        .agg(n=bt.count(), s=col("w").sum(), m=col("m").max())
    )
    f = f"'{table}/*.parquet'"
    want = duckdb.sql(
        f"SELECT f.k, count(*) AS n, sum(o.w) AS s, max(c.m) AS m FROM {f} f "
        f"JOIN (SELECT k, v AS w FROM {f} WHERE v < 20) o ON f.k = o.k "
        f"JOIN (SELECT k, count(*) AS m FROM {f} GROUP BY k) c ON f.k = c.k GROUP BY f.k"
    )
    base = bt.Config()
    shuffled = base.replace(optimizer=dataclasses.replace(base.optimizer, broadcast_max_bytes=1))
    with bt.config_context(shuffled):
        assert_same(ds.collect(distributed=True, num_workers=workers, transport="flight"), want)
