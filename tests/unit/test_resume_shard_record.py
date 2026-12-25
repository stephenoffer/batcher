"""A resumed write divides its input as the first attempt did, or refuses."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher._internal.errors import PlanError
from batcher.dist.executors.partition_io import partition_descriptors
from batcher.dist.executors.write import plan_write_shards
from batcher.io.base._layout import FileLayout, ShardRecord, claim_unsharded
from batcher.io.formats.structured.parquet import ParquetSource
from batcher.io.sink import SINKS

pytestmark = pytest.mark.unit


@pytest.fixture
def source(tmp_path):
    path = str(tmp_path / "in.parquet")
    pq.write_table(pa.table({"v": list(range(1000))}), path, row_group_size=50)
    return ParquetSource(path)


def _plan(source, out, workers, most=None, *, resume=False, layout=None, partition_by=None):
    return plan_write_shards(
        lambda n, m: partition_descriptors(source, n, max_partitions=m),
        workers,
        most,
        sink=SINKS.get("parquet")(),
        path=str(out),
        partition_by=partition_by,
        layout=layout,
        resume=resume,
    )


def _splits(parts):
    return [[s.identity() for s in p["splits"]] for p in parts]


@pytest.mark.parametrize("now", [(2, None), (9, None), (4, 16)])
def test_a_resume_repeats_the_recorded_division(source, tmp_path, now):
    first = _plan(source, tmp_path / "out", 4, 6)
    fresh = _plan(source, tmp_path / "other", *now)
    assert _splits(fresh) != _splits(first), "this fan-out divides the input the same anyway"
    assert _splits(_plan(source, tmp_path / "out", *now, resume=True)) == _splits(first)


@pytest.mark.parametrize(
    "changed", [{"layout": FileLayout(max_rows_per_file=10)}, {"partition_by": ["v"]}]
)
def test_a_resume_that_would_name_files_differently_is_refused(source, tmp_path, changed):
    _plan(source, tmp_path / "out", 4)
    with pytest.raises(PlanError, match="has changed since the write"):
        _plan(source, tmp_path / "out", 4, resume=True, **changed)


def test_a_first_attempt_may_ask_to_resume(source, tmp_path):
    """The same command line is used for the first run and for every retry."""
    first = _plan(source, tmp_path / "out", 4, resume=True)
    assert _splits(_plan(source, tmp_path / "out", 2, resume=True)) == _splits(first)


def test_files_of_unknown_division_are_not_resumed(source, tmp_path):
    hive = tmp_path / "out" / "g=1"
    hive.mkdir(parents=True)
    pq.write_table(pa.table({"v": [1]}), str(hive / "part-00000.parquet"))
    with pytest.raises(PlanError, match="no record of how"):
        _plan(source, tmp_path / "out", 4, resume=True)


def test_one_node_cannot_finish_a_sharded_write_but_can_replace_it(source, tmp_path):
    sink, out = SINKS.get("parquet")(), str(tmp_path / "out")
    _plan(source, out, 4)
    with pytest.raises(PlanError, match="started by a distributed write"):
        claim_unsharded(sink, out, resume=True)
    claim_unsharded(sink, out, resume=False)
    assert ShardRecord.load(sink, out) is None
