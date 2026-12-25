"""Out-of-core scratch left by a killed process is reclaimed; a live process's is not.

`carbonite.spill.scratch.scratch_dir` allocates the working directory of every distributed
out-of-core breaker and of the result cache's disk tier. Its `rmtree`/`atexit` cleanup does
not run on `SIGKILL`, so a directory abandoned by an OOM-killed process used to stay on the
spill volume forever. The directory now carries its owner's pid, and the next allocation
under the same root sweeps the ones whose owner is gone.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest

from batcher._internal.paths import owner_is_gone, owner_tag
from batcher.carbonite.spill import scratch
from batcher.carbonite.spill.store import SpillTier
from batcher.config import Config, MemoryConfig, config_context

pytestmark = pytest.mark.unit


def _tag(pid: int) -> str:
    """The owner tag process `pid` of this machine would have."""
    return f"{owner_tag().partition('-')[0]}-{pid}"


def _dead_owner() -> str:
    """The owner tag of a process that has already exited."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return _tag(child.pid)


def test_a_dead_owners_scratch_is_swept_and_nothing_else_is(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(scratch, "_SWEPT", set())
    prefix = "batcher_orphan_test_"
    gone = _dead_owner()
    dead = tmp_path / f"{prefix}{gone}-abc"
    elsewhere = tmp_path / f"{prefix}0000000000000000-{gone.partition('-')[2]}-abc"
    live = tmp_path / f"{prefix}{_tag(os.getppid())}-def"  # the test runner's parent: alive
    not_ours = tmp_path / f"{prefix}notapid"
    other_prefix = tmp_path / f"batcher_cache_{gone}-ghi"
    for d in (dead, elsewhere, live, not_ours, other_prefix):
        d.mkdir()
        (d / "part-0.arrow").write_bytes(b"x")

    with config_context(Config().replace(memory=MemoryConfig(spill_dir=str(tmp_path)))):
        work_dir, owned = scratch.scratch_dir(None, prefix)

    assert owned
    assert Path(work_dir).name.startswith(f"{prefix}{owner_tag()}-")
    assert not dead.exists(), "a dead process's scratch must be reclaimed"
    assert elsewhere.exists(), "another machine's process cannot be judged from here"
    assert live.exists(), "a live process's scratch must never be touched"
    assert not_ours.exists(), "a name this module did not create must never be touched"
    assert other_prefix.exists(), "a sweep only considers its own prefix"


def test_an_owner_is_gone_only_when_this_machine_can_say_so():
    gone = _dead_owner()
    assert owner_is_gone(gone)
    pid = gone.partition("-")[2]
    for tag in (owner_tag(), f"0000000000000000-{pid}", f"unknown-{pid}", pid, "", f"{gone}-0"):
        assert not owner_is_gone(tag), tag


def test_a_bounded_reducers_directory_is_swept_the_same_way(tmp_path: Path, monkeypatch):
    from batcher.dist.flight_worker import _reduce_work_dir

    monkeypatch.setattr(scratch, "_SWEPT", set())
    gone = _dead_owner()
    dead = tmp_path / f"bc_flight_reduce_{gone}-abc"
    elsewhere = tmp_path / f"bc_flight_reduce_0000000000000000-{gone.partition('-')[2]}-abc"
    dead.mkdir()
    elsewhere.mkdir()

    work = _reduce_work_dir("bc_flight_reduce_", str(tmp_path))

    assert Path(work).is_dir()
    assert not dead.exists()
    assert elsewhere.exists(), "a reducer still running on another node lost its input"


def test_the_new_directory_is_never_swept_by_its_own_process(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(scratch, "_SWEPT", set())
    with config_context(Config().replace(memory=MemoryConfig(spill_dir=str(tmp_path)))):
        first, _ = scratch.scratch_dir(None, "batcher_self_")
        monkeypatch.setattr(scratch, "_SWEPT", set())
        second, _ = scratch.scratch_dir(None, "batcher_self_")
    assert Path(first).exists() and Path(second).exists() and first != second


def test_an_explicit_directory_is_the_callers_and_is_not_swept(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(scratch, "_SWEPT", set())
    orphan = tmp_path / f"batcher_x_{_dead_owner()}-zz"
    orphan.mkdir()
    work_dir, owned = scratch.scratch_dir(str(tmp_path), "batcher_x_")
    assert work_dir == str(tmp_path) and not owned
    assert orphan.exists(), "a caller-owned directory is not this module's to clean"


def test_two_queries_sharing_a_remote_uri_keep_their_own_files(tmp_path: Path):
    """Bucket files are named by number, so under one prefix each query overwrote the other's.

    Both stores are given a directory of the same name, as two machines would have: even the
    pid in it can repeat. The local budget is spent by one byte, so both buckets go remote.
    """
    remote = tmp_path / "remote"
    remote.mkdir()
    dirs = [tmp_path / host / "batcher_spill_7-abc" for host in ("host-a", "host-b")]
    for d in dirs:
        d.mkdir(parents=True)
    memory = MemoryConfig(spill_remote_uri=remote.as_uri(), spill_local_budget_bytes=1)
    with config_context(Config().replace(memory=memory)):
        stores = [scratch.make_store(str(d)) for d in dirs]

    handles = []
    for value, store in enumerate(stores):
        for name in ("bucket_0", "bucket_1"):  # the first bucket spends the local budget
            writer = store.writer(name)
            writer.write(pa.record_batch({"v": [value]}))
            handle = writer.close()
        handles.append(handle)
    assert [handle.tier for handle in handles] == [SpillTier.REMOTE] * 2  # the control

    assert stores[0].read(handles[0])[0].to_pydict() == {"v": [0]}
    stores[1].cleanup()
    assert stores[0].read(handles[0])[0].to_pydict() == {"v": [0]}
