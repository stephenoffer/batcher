"""`write(resume=True)` keeps every row once when the run that resumes is shaped differently.

A shard is skipped because its file exists, so the file has to hold what the shard would
write now. The first attempt may have run on more workers, or fewer.
"""

from __future__ import annotations

import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import PlanError

pytestmark = pytest.mark.integration

_ROWS = 4_000


@pytest.fixture
def source(cluster_tmp_path) -> str:
    root = cluster_tmp_path / "src"
    root.mkdir()
    for i in range(8):
        rows = list(range(i * 500, (i + 1) * 500))
        pq.write_table(
            pa.table({"v": rows, "g": [v % 3 for v in rows]}),
            str(root / f"{i}.parquet"),
            row_group_size=100,
        )
    return str(root)


def _data_files(out: str) -> list[str]:
    return sorted(
        os.path.join(d, f) for d, _, names in os.walk(out) for f in names if f.startswith("part-")
    )


@pytest.mark.parametrize("then", [2, 7], ids=["fewer", "more"])
@pytest.mark.parametrize("shape", ["scan", "udf", "partitioned"])
def test_a_resume_on_another_worker_count_keeps_every_row_once(
    source, cluster_tmp_path, shape, then
):
    ds = bt.read.parquet(source)
    if shape == "udf":
        ds = ds.map_batches(lambda batch: batch)  # shipped by value
    opts = {"partition_by": ["g"]} if shape == "partitioned" else {}
    out = str(cluster_tmp_path / "out")
    ds.write.parquet(out, distributed=True, num_workers=4, **opts)
    files = _data_files(out)
    assert len(files) > 1, "one shard: there is nothing to divide differently"
    os.remove(files[0])
    os.remove(f"{out}/_SUCCESS")
    kept = {f: os.stat(f).st_mtime_ns for f in files[1:]}

    ds.write.parquet(out, distributed=True, num_workers=then, resume=True, **opts)

    assert sorted(bt.read.parquet(out).to_pydict()["v"]) == list(range(_ROWS))
    assert {f: os.stat(f).st_mtime_ns for f in kept} == kept, "a finished file was rewritten"


def test_a_resume_after_the_input_grew_is_refused(source, cluster_tmp_path):
    out = str(cluster_tmp_path / "out")
    bt.read.parquet(source).write.parquet(out, distributed=True, num_workers=4)
    before = _data_files(out)
    pq.write_table(pa.table({"v": [9_999], "g": [0]}), f"{source}/8.parquet")
    with pytest.raises(PlanError, match="has changed since the write"):
        bt.read.parquet(source).write.parquet(out, distributed=True, num_workers=4, resume=True)
    assert _data_files(out) == before


def test_one_node_and_many_do_not_finish_each_others_writes(source, cluster_tmp_path):
    ds = bt.read.parquet(source)
    sharded, single = str(cluster_tmp_path / "sharded"), str(cluster_tmp_path / "single")
    ds.write.parquet(sharded, distributed=True, num_workers=4)
    with pytest.raises(PlanError, match="started by a distributed write"):
        ds.write.parquet(sharded, distributed=False, max_rows_per_file=300, resume=True)

    ds.write.parquet(single, distributed=False, max_rows_per_file=300)
    with pytest.raises(PlanError, match="no record of how"):
        ds.write.parquet(single, distributed=True, num_workers=4, resume=True)


def test_a_single_node_overwrite_forgets_the_sharded_write_it_replaced(source, cluster_tmp_path):
    ds = bt.read.parquet(source)
    out = str(cluster_tmp_path / "out")
    ds.write.parquet(out, distributed=True, num_workers=4)
    ds.write.parquet(out, distributed=False, max_rows_per_file=300)
    with pytest.raises(PlanError, match="no record of how"):
        ds.write.parquet(out, distributed=True, num_workers=4, resume=True)
    assert sorted(bt.read.parquet(out).to_pydict()["v"]) == list(range(_ROWS))
