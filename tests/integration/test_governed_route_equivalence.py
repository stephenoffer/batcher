"""One policy, every route, the same rows: what a principal may see does not depend on the path.

Review action GV01. `tests/integration/test_governance_enforcement.py` pins each route on its
own against what the policy allows. This file holds the routes against *each other*: for each
principal, every route returns exactly the rows a plain `collect()` returns, and that
`collect()` is itself checked against the policy, written out here independently. The
principals run one after the other in one process, so a plan memo or result cache that let
one principal's answer reach the other would show as a difference.

The routes are the ones that build or run a plan differently: SQL over the governed
`Dataset`, a second read of a `Dataset.cache()` (served by the result cache),
`iter_batches`, the out-of-core path, an export read back, a `files_incremental` stream over
the same directory, the metadata-answered `count()` and `min`/`max`, and a two-worker
distributed run. The source is two files, so the two workers each scan one.

The governance rewrite is applied where a source becomes a `Dataset` (`api.session._scan`),
so a route cannot reach the data without it; under `governance.mode = "strict"` a read with
no `security()` block is refused there, before anything is produced. The batch read's
refusal is pinned by `test_governance_mode.py`; the stream's is pinned here.
"""

from __future__ import annotations

import dataclasses
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import AccessDeniedError
from batcher.carbonite.cache import result_cache
from batcher.config import active_config, set_config

pytestmark = pytest.mark.integration

_FILES = {
    "part-0.parquet": {"id": [1, 3], "region": ["EU", "US"], "email": ["a@x.com", "c@y.com"]},
    "part-1.parquet": {"id": [2, 4], "region": ["EU", "US"], "email": ["b@x.com", "d@y.com"]},
}
#: Per principal's region: the rows the policy allows, with `email` masked to its last five.
EXPECTED = {
    "EU": [(1, "EU", "XXx.com"), (2, "EU", "XXx.com")],
    "US": [(3, "US", "XXy.com"), (4, "US", "XXy.com")],
}
PRINCIPALS = [
    bt.Principal("ana", roles=["analyst"], attrs={"region": "EU"}),
    bt.Principal("bob", roles=["analyst"], attrs={"region": "US"}),
]


@pytest.fixture
def customers(cluster_tmp_path) -> str:
    # Shared storage on a cluster: the two-worker route reads it from other nodes.
    root = cluster_tmp_path / "customers"
    root.mkdir()
    for name, columns in _FILES.items():
        pq.write_table(pa.table(columns), str(root / name))
    return str(root)


@pytest.fixture
def catalog(customers):
    return (
        bt.SecurityCatalog()
        .grant("analyst", on=customers, select=["id", "region", "email"])
        .mask_column(customers, "email", lambda c: bt.mask(c, show_last=5))
        .filter_rows(customers, lambda p: bt.col("region") == p.attrs["region"])
    )


def _rows(table: pa.Table) -> list[tuple]:
    columns = (table.column(n).to_pylist() for n in ("id", "region", "email"))
    return sorted(zip(*columns, strict=True))


def _check_policy(rows: list[tuple], region: str) -> None:
    """The plain `collect()` route against the policy, stated without asking Batcher."""
    assert rows == EXPECTED[region], f"collect() is not what the policy allows for {region}"


def _cache_hit(ds: bt.Dataset) -> pa.Table:
    """A `Dataset.cache()` result read a second time, which the result cache serves."""
    cached = ds.cache()
    cached.collect()
    hits = result_cache().stats()["hits"]
    table = cached.collect()
    assert result_cache().stats()["hits"] == hits + 1, "the second read was not a cache hit"
    return table


def _routes(ds: bt.Dataset, tmp_path, tag: str) -> dict[str, pa.Table]:
    out = str(tmp_path / f"export-{tag}")
    ds.write.parquet(out)
    return {
        "sql": bt.sql("SELECT id, region, email FROM t", t=ds).collect(),
        "result cache": _cache_hit(ds),
        "iter_batches": pa.Table.from_batches(list(ds.iter_batches())),
        "out of core": ds.collect(spill=True),
        "export": bt.read.parquet(out).collect(),
    }


@pytest.mark.parametrize("order", ["EU first", "US first"])
def test_every_route_returns_the_collected_rows_for_each_principal(
    catalog, customers, tmp_path, order
):
    principals = PRINCIPALS if order == "EU first" else PRINCIPALS[::-1]
    for principal in principals:
        region = principal.attrs["region"]
        with bt.security(catalog, principal):
            ds = bt.read.parquet(customers).select("id", "region", "email")
        base = _rows(ds.collect())
        _check_policy(base, region)
        for route, table in _routes(ds, tmp_path, f"{order}-{region}".replace(" ", "")).items():
            assert _rows(table) == base, f"{route} differs from collect() for {region}"
        ids = [r[0] for r in base]
        assert ds.count() == len(base), "the metadata-answered count saw other rows"
        bounds = ds.agg(lo=bt.col("id").min(), hi=bt.col("id").max()).to_pydict()
        assert (bounds["lo"], bounds["hi"]) == ([min(ids)], [max(ids)])


def test_a_stream_over_the_governed_directory_returns_the_same_rows(catalog, customers, tmp_path):
    for principal in PRINCIPALS:
        region = principal.attrs["region"]
        with bt.security(catalog, principal):
            ds = bt.read.parquet(customers).select("id", "region", "email")
            stream = bt.read.files_incremental(
                customers, "parquet", state_dir=str(tmp_path / f"seen-{region}")
            ).select("id", "region", "email")
        stream.write.memory(
            f"gv01_{region}",
            trigger=bt.Trigger.available_now(),
            checkpoint=str(tmp_path / f"ck-{region}"),
        ).await_termination()
        assert _rows(bt.read_memory(f"gv01_{region}").collect()) == _rows(ds.collect())


def test_strict_mode_refuses_a_stream_before_it_produces_anything(customers, tmp_path):
    original = active_config()
    strict = dataclasses.replace(original.governance, mode="strict")
    set_config(original.replace(governance=strict))
    out = str(tmp_path / "never")
    try:
        with pytest.raises(AccessDeniedError, match="ungoverned read"):
            bt.read.files_incremental(customers, "parquet").write(
                out, format="parquet", trigger=bt.Trigger.available_now()
            ).await_termination()
    finally:
        set_config(original)
    assert not os.path.exists(out), "the refused stream wrote output"


def test_two_workers_return_the_collected_rows_for_each_principal(catalog, customers):
    ray = pytest.importorskip("ray", reason="the distributed route needs Ray")
    if not ray.is_initialized():
        ray.init(address="local", ignore_reinit_error=True, include_dashboard=False)
    for principal in PRINCIPALS:
        with bt.security(catalog, principal):
            ds = bt.read.parquet(customers).select("id", "region", "email")
        single = _rows(ds.collect(distributed=False))
        _check_policy(single, principal.attrs["region"])
        assert _rows(ds.collect(distributed=True, num_workers=2)) == single
