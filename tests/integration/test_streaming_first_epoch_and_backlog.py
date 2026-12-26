"""A stream that reports success has read everything it was given.

Three ways it did not, each silent. A transient fault before anything was committed restarted
the loop but not the source, so the input already taken was never offered again. A pass whose
files held no rows ended an `available_now` drain with the rest of the backlog unread. And a
Delta stream was never asked for a second pass. The last group counts what discovering files
costs: a listing already carries each file's size, and a capped trigger needs one listing for
the backlog, not one per trigger.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher._internal.errors import ResourceError
from batcher.core.streaming_runner import LocalRunner
from batcher.io.formats.streaming import autoloader
from batcher.io.formats.streaming.autoloader import IncrementalFileSource
from batcher.io.formats.streaming.checkpoint import CheckpointStore, recover

pytestmark = pytest.mark.integration


def _landing(tmp_path: Path, sizes: list[int]) -> Path:
    """A directory of Parquet files with `sizes` rows, numbered through in `a`."""
    data = tmp_path / "landing"
    data.mkdir()
    start = 0
    for i, rows in enumerate(sizes):
        values = pa.array(range(start, start + rows), type=pa.int64())
        pq.write_table(pa.table({"a": values}), str(data / f"f{i:03d}.parquet"))
        start += rows
    return data


def _stream(tmp_path: Path, data: Path, **options: object) -> bt.Dataset:
    return bt.read.files_incremental(
        str(data), "parquet", state_dir=str(tmp_path / "seen"), **options
    )


def _drain(ds: bt.Dataset, name: str, tmp_path: Path, **options: object) -> dict:
    query = ds.write.memory(
        name, trigger=bt.Trigger.available_now(), checkpoint=str(tmp_path / "ck"), **options
    )
    assert query.await_termination(timeout=60)
    return bt.read_memory(name).to_pydict()


# --- a transient fault before the first commit ------------------------------------------------
@pytest.mark.parametrize("faulty", [0, 2])
def test_a_fault_reading_a_file_loses_no_file(tmp_path, monkeypatch, faulty):
    data = _landing(tmp_path, [3, 3, 3, 3])
    real, failed = IncrementalFileSource._read_file, []

    def flaky(self, path, skip, projection):
        if path.endswith(f"f{faulty:03d}.parquet") and not failed:
            failed.append(path)
            raise ResourceError("worker lost")
        yield from real(self, path, skip, projection)

    monkeypatch.setattr(IncrementalFileSource, "_read_file", flaky)
    rows = _drain(_stream(tmp_path, data), f"first_epoch_{faulty}", tmp_path)
    assert failed
    assert sorted(rows["a"]) == list(range(12))


def _fail_first_publish(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first epoch reaches the processor, then its sink write is lost."""
    real, failed = LocalRunner.publish, []

    def flaky(self, batch_id, staged):
        if not failed:
            failed.append(batch_id)
            self._processor.process(staged)
            raise ResourceError("sink connection lost")
        return real(self, batch_id, staged)

    monkeypatch.setattr(LocalRunner, "publish", flaky)


def test_a_stateless_first_epoch_is_published_again(tmp_path, monkeypatch):
    data = _landing(tmp_path, [3, 3, 3])
    _fail_first_publish(monkeypatch)
    rows = _drain(_stream(tmp_path, data), "first_publish", tmp_path)
    assert sorted(rows["a"]) == list(range(9))


def test_a_first_epoch_already_in_the_state_surfaces_its_fault(tmp_path, monkeypatch):
    """Nothing restores a fold to empty in place, so continuing would count the epoch twice."""
    data = _landing(tmp_path, [3, 3, 3])
    total = _stream(tmp_path, data).agg(s=col("a").sum())
    with monkeypatch.context() as patch:
        _fail_first_publish(patch)
        with pytest.raises(ResourceError, match="sink connection lost"):
            _drain(total, "first_state", tmp_path, output_mode="complete")
    # Another run of the same dataset starts from an empty fold and is offered every file.
    assert _drain(total, "first_state_again", tmp_path, output_mode="complete") == {"s": [36]}


# --- a pass that yields no rows ---------------------------------------------------------------
@pytest.mark.parametrize("sizes", [[0, 3, 3], [3, 0, 0, 3]])
def test_empty_files_do_not_end_a_capped_drain(tmp_path, sizes):
    data = _landing(tmp_path, sizes)
    ds = _stream(tmp_path, data, max_files_per_trigger=1)
    assert sorted(_drain(ds, f"empty_{len(sizes)}", tmp_path)["a"]) == list(range(sum(sizes)))


# --- what discovery costs ---------------------------------------------------------------------
class _Counting:
    """The real filesystem, counting listings and per-file size requests."""

    def __init__(self, fs: object, calls: Counter) -> None:
        self._fs, self._calls = fs, calls

    def __getattr__(self, name: str) -> object:
        return getattr(self._fs, name)

    def expand(self, *args: object, **kwargs: object) -> list[str]:
        self._calls["list"] += 1
        return self._fs.expand(*args, **kwargs)

    def size(self, path: str) -> int:
        self._calls["size"] += 1
        return self._fs.size(path)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Counter:
    counted: Counter = Counter()
    real = autoloader.resolve_filesystem
    monkeypatch.setattr(
        autoloader, "resolve_filesystem", lambda path, **kw: _Counting(real(path, **kw), counted)
    )
    return counted


def test_sizes_come_from_the_listing(tmp_path, calls):
    source = IncrementalFileSource(
        str(_landing(tmp_path, [1] * 20)),
        "parquet",
        state_dir=str(tmp_path / "seen"),
        max_bytes_per_trigger=1 << 30,
    )
    assert len(source.discover()) == 20
    assert calls == {"list": 1}


def test_a_capped_backlog_is_listed_once(tmp_path, calls):
    data = _landing(tmp_path, [1] * 20)
    source = IncrementalFileSource(
        str(data), "parquet", state_dir=str(tmp_path / "seen"), max_files_per_trigger=2
    )
    taken = [source.discover() for _ in range(10)]
    assert [len(files) for files in taken] == [2] * 10
    assert sorted(path for files in taken for path in files) == sorted(
        str(p) for p in data.iterdir()
    )
    assert calls["list"] == 1
    # A file that arrived meanwhile is found once the listed backlog is spent.
    pq.write_table(pa.table({"a": pa.array([99], type=pa.int64())}), str(data / "a-late.parquet"))
    assert [Path(p).name for p in source.discover()] == ["a-late.parquet"]
    assert source.discover() == []


def test_a_file_rewritten_while_it_waited_is_recorded_as_it_is_read(tmp_path):
    data = _landing(tmp_path, [1, 1])
    source = IncrementalFileSource(
        str(data), "parquet", state_dir=str(tmp_path / "seen"), max_files_per_trigger=1
    )
    source.discover()
    waiting = data / "f001.parquet"
    pq.write_table(pa.table({"a": pa.array(range(5000), type=pa.int64())}), str(waiting))
    assert source.discover() == [str(waiting)]
    assert source._identity(str(waiting))[0] == waiting.stat().st_size


def test_a_waiting_file_that_is_deleted_is_skipped(tmp_path):
    data = _landing(tmp_path, [1, 1, 1])
    source = IncrementalFileSource(
        str(data), "parquet", state_dir=str(tmp_path / "seen"), max_files_per_trigger=1
    )
    source.discover()
    (data / "f001.parquet").unlink()
    assert [Path(p).name for p in source.discover()] == ["f002.parquet"]


# --- Delta ------------------------------------------------------------------------------------
def _commit(uri: str, value: int) -> None:
    deltalake = pytest.importorskip("deltalake")
    first = {"configuration": {"delta.enableChangeDataFeed": "true"}} if value == 0 else {}
    table = pa.table({"a": pa.array([value], type=pa.int64())})
    deltalake.write_deltalake(uri, table, mode="append", **first)


def _wait_for(done: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 20
    while not done():
        assert time.monotonic() < deadline, "the stream did not get there"
        time.sleep(0.02)


def test_a_capped_delta_drain_reads_the_whole_backlog(tmp_path):
    uri = str(tmp_path / "t")
    for value in range(5):
        _commit(uri, value)
    ds = bt.read.delta(uri, stream=True, starting_version=0, max_versions_per_trigger=1)
    assert sorted(_drain(ds, "delta_backlog", tmp_path)["a"]) == list(range(5))


def test_a_continuous_delta_stream_reads_a_later_commit(tmp_path):
    uri = str(tmp_path / "t")
    _commit(uri, 0)
    query = bt.read.delta(uri, stream=True, starting_version=0).write.memory(
        "delta_live", trigger=bt.Trigger.processing_time(0.05)
    )
    try:
        _wait_for(lambda: query.status.total_output_rows == 1)
        _commit(uri, 1)
        _wait_for(lambda: query.status.total_output_rows == 2)
        assert sorted(bt.read_memory("delta_live").to_pydict()["a"]) == [0, 1]
    finally:
        query.stop()


def test_a_delta_window_of_deletes_does_not_end_the_drain(tmp_path):
    deltalake = pytest.importorskip("deltalake")
    uri = str(tmp_path / "t")
    _commit(uri, 0)
    deltalake.DeltaTable(uri).delete("a = 0")
    _commit(uri, 7)
    ds = bt.read.delta(uri, stream=True, starting_version=0, max_versions_per_trigger=1)
    assert sorted(_drain(ds, "delta_deletes", tmp_path)["a"]) == [0, 7]


def test_a_delta_stream_killed_while_idle_does_not_rewrite_its_last_window(tmp_path):
    """The window's end is recorded as its pass ends, not when the next commit arrives."""
    uri, checkpoint = str(tmp_path / "t"), str(tmp_path / "ck")
    _commit(uri, 0)
    ds = bt.read.delta(uri, stream=True, starting_version=0)
    query = ds.write.memory(
        "delta_idle", trigger=bt.Trigger.processing_time(0.05), checkpoint=checkpoint
    )
    try:
        _wait_for(lambda: query.status.total_output_rows == 1)
        _wait_for(lambda: _resumes_at(checkpoint) == {"version": 0})
    finally:
        query.stop()


def _resumes_at(checkpoint: str) -> dict | None:
    """The source position a restart would take from `checkpoint` as it stands on disk."""
    store = CheckpointStore(checkpoint)
    try:
        return recover(store).seek.get(0)
    finally:
        store.close()
