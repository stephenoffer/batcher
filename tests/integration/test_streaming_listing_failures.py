"""An incremental file stream reads a failed listing as a failure, and a blip as a blip.

Review action ST09. Each pass of `files_incremental` lists the watched path. A listing that
proves the path empty or absent is the idle case and ends an `available_now` job cleanly. A
listing that *fails* says nothing about what is there: a denial must fail the job rather than
let it finish as if it had drained everything, and a throttle or a dropped connection gets
the bounded retry a file read already gets, where it used to kill the stream outright.

The failures are scripted at the filesystem seam the source lists through, with the message
shapes pyarrow's own S3 filesystem raises, so the whole path from source to query handle is
what is tested.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.io.formats.streaming import autoloader

pytestmark = pytest.mark.integration

_SLOW_DOWN = (
    "When listing objects under key 'landing' in bucket 'b': AWS Error SLOW_DOWN during "
    "ListObjectsV2 operation: Please reduce your request rate."
)
_DENIED = (
    "When listing objects under key 'landing' in bucket 'b': AWS Error ACCESS_DENIED during "
    "ListObjectsV2 operation: Access Denied"
)


class _Script:
    """Failures for the listings to raise in turn, and how many listings were attempted."""

    def __init__(self) -> None:
        self.failures: list[BaseException] = []
        self.listings = 0


class _ScriptedListing:
    """The real filesystem, whose listings raise the script's failures first."""

    def __init__(self, fs: object, script: _Script) -> None:
        self._fs = fs
        self._script = script

    def __getattr__(self, name: str) -> object:
        return getattr(self._fs, name)

    def expand(self, path: str, *, suffix: str | tuple[str, ...]) -> list[str]:
        self._script.listings += 1
        if self._script.failures:
            raise self._script.failures.pop(0)
        return self._fs.expand(path, suffix=suffix)


def _stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: list[BaseException]):
    """A defined stream over one two-row file, whose listings from here on fail in turn."""
    data = tmp_path / "landing"
    data.mkdir()
    pq.write_table(pa.table({"a": pa.array([1, 2], type=pa.int64())}), str(data / "f0.parquet"))
    real = autoloader.resolve_filesystem
    script = _Script()

    def scripted(path: str, **kwargs: object) -> _ScriptedListing:
        return _ScriptedListing(real(path, **kwargs), script)

    monkeypatch.setattr(autoloader, "resolve_filesystem", scripted)
    ds = bt.read.files_incremental(str(data), "parquet", state_dir=str(tmp_path / "seen"))
    script.failures.extend(failures)
    script.listings = 0
    return ds, data, script


def _run(ds: bt.Dataset, name: str, tmp_path: Path) -> bt.StreamingQuery:
    return ds.write.memory(
        name, trigger=bt.Trigger.available_now(), checkpoint=str(tmp_path / "checkpoint")
    )


def test_a_throttled_listing_is_retried_and_the_job_drains(tmp_path, monkeypatch):
    ds, _, script = _stream(tmp_path, monkeypatch, [OSError(_SLOW_DOWN)])
    query = _run(ds, "st09_throttled", tmp_path)
    assert query.await_termination(timeout=60)
    assert sorted(bt.read_memory("st09_throttled").to_pydict()["a"]) == [1, 2]
    assert script.listings >= 2  # the throttled pass and its retry


def test_a_listing_throttled_past_the_retry_budget_fails_the_job(tmp_path, monkeypatch):
    ds, _, _ = _stream(tmp_path, monkeypatch, [OSError(_SLOW_DOWN) for _ in range(20)])
    query = _run(ds, "st09_outage", tmp_path)
    with pytest.raises(OSError, match="SLOW_DOWN"):
        query.await_termination(timeout=60)


def test_a_denied_listing_fails_the_job_on_the_first_attempt(tmp_path, monkeypatch):
    ds, _, script = _stream(tmp_path, monkeypatch, [PermissionError(_DENIED)])
    query = _run(ds, "st09_denied", tmp_path)
    with pytest.raises(PermissionError, match="ACCESS_DENIED"):
        query.await_termination(timeout=60)
    assert query.status.message.startswith("Failed: PermissionError")
    assert script.listings == 1  # a denial is a fact, so it is not retried


def test_an_emptied_reachable_prefix_ends_the_job_successfully(tmp_path, monkeypatch):
    ds, data, _ = _stream(tmp_path, monkeypatch, [])
    (data / "f0.parquet").unlink()  # the schema is known; the listing now proves it empty
    query = _run(ds, "st09_empty", tmp_path)
    assert query.await_termination(timeout=60)
    assert query.exception() is None
    assert query.status.message == "Stopped"


def test_the_listing_goes_to_the_store_the_reads_go_to(tmp_path, monkeypatch):
    # `filesystem=` (and `storage_options=`) reached the reader but not the listing, which
    # asked the default filesystem instead: a store it cannot see read as "does not exist",
    # and one it can see under the same name answered for the wrong store.
    store = tmp_path / "store"
    (store / "landing").mkdir(parents=True)
    pq.write_table(pa.table({"a": pa.array([7], type=pa.int64())}), str(store / "landing/f.pq"))
    monkeypatch.chdir(tmp_path)  # "landing" does not exist relative to here
    ds = bt.read.files_incremental(
        "landing",
        "parquet",
        suffix=".pq",
        state_dir=str(tmp_path / "seen"),
        filesystem=pafs.SubTreeFileSystem(str(store), pafs.LocalFileSystem()),
    )
    query = _run(ds, "st09_store", tmp_path)
    assert query.await_termination(timeout=60)
    assert bt.read_memory("st09_store").to_pydict()["a"] == [7]
