"""A destructive table-sink mode is refused on the driver, before any shard writes.

Every shard of a distributed write to a table sink (SQL, NoSQL, vector) writes the *same*
target, so a mode that discards what the target held -- ``overwrite``, ADBC's ``replace`` --
would let each shard erase the ones before it. Each sink refuses such a mode past shard 0,
but only inside the shard, and the shards are dispatched together: shard 0 truncated the
table and inserted its rows while the others raised. The job failed *and* the table had lost
its old rows and held a fraction of the new ones.

So the refusal is asked on the driver first, of the one attribute every table sink declares
(`destructive_modes`), and these tests prove what matters about it: when it refuses, no
shard has run. No Ray is needed -- the dispatch is replaced by a loop that runs each shard in
turn, which is exactly the order in which shard 0 got its write in before the others raised.
"""

from __future__ import annotations

import contextlib

import pyarrow as pa
import pytest

from batcher._internal.errors import BackendError
from batcher.dist.executors import write as dist_write
from batcher.io.formats import SINKS
from batcher.io.formats.sql.clickhouse import ClickHouseSink
from batcher.plan.logical import Scan
from batcher.plan.schema import SchemaRef

pytestmark = pytest.mark.unit

_CASES = [
    ("clickhouse", {"host": "h", "mode": "overwrite"}, True),
    ("snowflake", {"connection_kwargs": {}, "mode": "overwrite"}, True),
    ("bigquery", {"mode": "overwrite"}, True),
    ("adbc", {"driver": "adbc_driver_sqlite", "mode": "overwrite"}, True),  # ADBC's `replace`
    ("adbc", {"driver": "adbc_driver_sqlite", "mode": "create"}, True),
    ("dbapi", {"module": "sqlite3", "mode": "overwrite"}, True),
    ("mongo", {"uri": "mongodb://h", "database": "d", "mode": "overwrite"}, True),
    ("clickhouse", {"host": "h", "mode": "append"}, False),
    # Staged, every shard fills its own staging table and `commit` overwrites once.
    ("dbapi", {"module": "sqlite3", "mode": "overwrite", "staged": True}, False),
    ("mongo", {"uri": "mongodb://h", "database": "d", "mode": "upsert"}, False),
    ("qdrant", {}, False),
    # Each file shard writes its own part file, so no mode of one can erase another's.
    ("parquet", {}, False),
]


def _refused(sink, shards: int) -> bool:
    try:
        dist_write._refuse_destructive_shards(sink, "t", shards)
    except BackendError as exc:
        assert "Nothing was written" in str(exc)
        return True
    return False


@pytest.mark.parametrize(("fmt", "kwargs", "refused"), _CASES, ids=lambda v: str(v))
def test_only_a_destructive_mode_over_several_shards_is_refused(fmt, kwargs, refused):
    sink = SINKS.get(fmt)(**kwargs)
    assert _refused(sink, 2) is refused
    assert _refused(sink, 1) is False, "one shard applies any mode exactly once"


class _Remote:
    """A shard task that runs where it is submitted: `.options(...).remote(...)` is the call."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def options(self, **_kwargs) -> _Remote:
        return self

    def remote(self, *args):
        return self._fn(*args)


@pytest.fixture
def written(monkeypatch) -> list[int]:
    """Run the dispatch in-process and record every shard the ClickHouse sink applied."""
    from batcher.dist.executors import partition_io, ray_runtime

    applied: list[int] = []

    def write(self, table, path):
        applied.append(table.num_rows)
        return []

    monkeypatch.setattr(ClickHouseSink, "write", write)
    monkeypatch.setattr(ray_runtime, "_ensure_ray", lambda workers: None)
    monkeypatch.setattr(ray_runtime, "engine_config_json", lambda **_k: "{}")
    monkeypatch.setattr(
        ray_runtime, "gather_map_results", lambda launch, n, **_k: [launch(i) for i in range(n)]
    )
    monkeypatch.setattr(dist_write, "_write_task_cpus", lambda: 1.0)
    monkeypatch.setattr(
        dist_write, "_write_task_scheduling", lambda cpus: contextlib.nullcontext({})
    )
    monkeypatch.setattr(
        partition_io, "partition_descriptors", lambda source, workers, **_k: [{}] * workers
    )

    def shard(map_ir, part, fmt, sink_kwargs, path, partition_by, idx, *_rest):
        sink = SINKS.get(fmt)(**sink_kwargs)
        return sink.write_partitioned(pa.table({"id": [idx]}), path, file_index=idx)

    monkeypatch.setattr(dist_write, "_write_plan_shard", _Remote(shard))
    return applied


def _write_plan(mode: str, workers: int):
    scan = Scan(0, SchemaRef.from_arrow(pa.schema([("id", pa.int64())])))
    return dist_write._distributed_write_plan(
        scan, [object()], "orders", "clickhouse", {"host": "h", "mode": mode}, None, workers
    )


def test_a_multi_shard_overwrite_writes_nothing(written):
    with pytest.raises(BackendError) as refused:
        _write_plan("overwrite", 3)
    assert written == [], "a shard truncated and wrote the table before the refusal"
    assert "Nothing was written" in str(refused.value)


def test_the_same_write_appending_reaches_every_shard(written):
    """The control: the in-process dispatch really runs shards, so the refusal stopped them."""
    _write_plan("append", 3)
    assert written == [1, 1, 1]


def test_a_single_shard_overwrite_still_writes(written):
    _write_plan("overwrite", 1)
    assert written == [1]


def test_a_resharded_result_is_refused_before_dispatch(written, monkeypatch):
    """`_distributed_write` (a collected result re-sharded) asks the same question first."""
    dispatched: list[int] = []
    monkeypatch.setattr(dist_write, "_write_shard", _Remote(lambda *a: dispatched.append(1)))
    sink = ClickHouseSink(host="h", mode="overwrite")
    with pytest.raises(BackendError, match="Nothing was written"):
        dist_write._distributed_write(sink, pa.table({"id": [1, 2, 3]}), "orders", None, 3)
    assert dispatched == [] and written == []
