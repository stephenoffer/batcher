"""Which distributed writes may run a shard twice, and what happens when one may not."""

from __future__ import annotations

import inspect

import pytest

from batcher._internal.errors import BackendError
from batcher.dist.executors.write import appends_in_place, shard_attempts
from batcher.io.base._layout import names_files_by_shard
from batcher.io.formats import SINKS

pytestmark = pytest.mark.unit

ray_errors = pytest.importorskip("ray.exceptions", reason="ray not installed")

#: Sinks whose shards append nothing: `commit` publishes what they staged, on the driver.
_COMMIT_ON_THE_DRIVER = {"delta", "iceberg"}


def test_every_sink_that_appends_per_shard_says_so():
    """A sink left out would have its rows stored twice when a worker is lost."""
    appending = []
    for name in SINKS.names():
        cls = SINKS.get(name)
        if not inspect.isclass(cls) or name in _COMMIT_ON_THE_DRIVER:
            continue
        mode = inspect.signature(cls).parameters.get("mode")
        modes = {*getattr(cls, "dml_modes", ()), *getattr(cls, "supported_modes", ())}
        if "append" not in modes and (mode is None or "append" not in str(mode.default)):
            continue
        appending.append(name)
        declared = getattr(cls, "unretryable_modes", None)
        assert declared is not None, f"{name} appends but declares no unretryable_modes"
        assert isinstance(declared, property) or "append" in declared, name
    assert len(appending) >= 8, appending


@pytest.mark.parametrize(
    ("fmt", "kwargs", "once"),
    [
        ("dbapi", {"module": "sqlite3", "mode": "append"}, True),
        ("dbapi", {"module": "sqlite3", "mode": "append", "staged": True}, False),
        ("dbapi", {"module": "sqlite3", "mode": "upsert", "key_columns": ["id"]}, False),
        ("adbc", {"driver": "adbc_driver_sqlite", "mode": "create_append"}, True),
        ("clickhouse", {"host": "h", "mode": "append"}, True),
        ("mongo", {"uri": "mongodb://h", "database": "d", "mode": "append"}, True),
        ("mongo", {"uri": "mongodb://h", "database": "d", "mode": "upsert"}, False),
        ("parquet", {}, False),
    ],
    ids=str,
)
def test_only_an_unrepeatable_shard_gets_one_attempt(fmt, kwargs, once):
    sink = SINKS.get(fmt)(**kwargs)
    assert appends_in_place(sink) is once
    with shard_attempts(sink, "t") as (policy, ray_too):
        assert ray_too is once
        assert (policy.max_attempts == 0) is once


def test_a_lost_worker_is_reported_and_a_failed_shard_keeps_its_own_error():
    sink = SINKS.get("dbapi")(module="sqlite3", mode="append")
    with (
        pytest.raises(BackendError, match=r"was not run again.*staged=True"),
        shard_attempts(sink, "t"),
    ):
        raise ray_errors.WorkerCrashedError()
    failed = ray_errors.RayTaskError("write", "no such table: t", ValueError("no such table"))
    with pytest.raises(ray_errors.RayTaskError), shard_attempts(sink, "t"):
        raise failed


def test_a_file_write_still_recovers():
    sink = SINKS.get("parquet")()
    assert names_files_by_shard(sink)
    with pytest.raises(ray_errors.WorkerCrashedError), shard_attempts(sink, "out"):
        raise ray_errors.WorkerCrashedError()
