"""Recovery rebuilds the committed state chain or refuses, naming the file that broke it.

Review action ST10. A stateful query's checkpoint holds a base snapshot and the deltas after
it, and recovery combines them. It used to take the newest snapshot at or before the last
commit and every delta file it found after that, so a deleted delta was a hole and a replaced
base was a different starting state: short or wrong totals, with no error. Each state file
now records the CRC-32 of the file before it, and each commit records the chain's head, so
recovery walks back from what was committed and stops at the first file that is missing or
not the one recorded, before it seeks any source. Pruning keeps exactly that chain.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path

import pyarrow as pa
import pytest
from pyarrow import ipc

import batcher as bt
from batcher._internal.errors import CommitError
from batcher.config import option_context
from batcher.io.formats.streaming.checkpoint.logs import CommitLog
from batcher.io.formats.streaming.checkpoint.store import CheckpointStore

pytestmark = pytest.mark.integration


def _batch(tag: int) -> pa.RecordBatch:
    return pa.record_batch({"k": [tag], "v": [tag * 10]})


def _ids(chain: list[pa.RecordBatch]) -> list[int]:
    return [batch.column("k")[0].as_py() for batch in chain]


def _state_dir(ckpt: Path) -> Path:
    return ckpt / "state"


def _chained(ckpt: Path) -> CheckpointStore:
    """A store holding snapshot 5 and deltas 6 and 7, with 7 committed."""
    store = CheckpointStore(str(ckpt))
    store.state.snapshot(5, _batch(5))
    store.state.snapshot_delta(6, _batch(6))
    store.state.snapshot_delta(7, _batch(7))
    store.commit(7)
    return store


# --- the store --------------------------------------------------------------------------


def test_an_intact_chain_restores_from_the_committed_head(tmp_path):
    store = _chained(tmp_path / "ckpt")
    head = store.commits.state_head(7)
    assert head is not None and head[0] == 7
    assert _ids(store.state.restore_chain(7, head=head)) == [5, 6, 7]


def test_a_deleted_middle_delta_is_named_rather_than_skipped(tmp_path):
    store = _chained(tmp_path / "ckpt")
    os.remove(_state_dir(tmp_path / "ckpt") / "batch-00000006.delta.arrow")
    with pytest.raises(CommitError, match="micro-batch 6 is missing"):
        store.state.restore_chain(7, head=store.commits.state_head(7))
    # Without the committed head too: delta 7 names the file it was written after.
    with pytest.raises(CommitError, match="micro-batch 6 is missing"):
        CheckpointStore(str(tmp_path / "ckpt")).state.restore_chain(7)


def test_a_deleted_newest_delta_is_named_from_the_commit(tmp_path):
    store = _chained(tmp_path / "ckpt")
    os.remove(_state_dir(tmp_path / "ckpt") / "batch-00000007.delta.arrow")
    with pytest.raises(CommitError, match="micro-batch 7 is missing"):
        store.state.restore_chain(7, head=store.commits.state_head(7))


def test_a_swapped_base_is_named(tmp_path):
    store = _chained(tmp_path / "ckpt")
    other = CheckpointStore(str(tmp_path / "other"))
    other.state.snapshot(5, _batch(99))  # a valid snapshot, but not the one 6 was written on
    shutil.copy(
        _state_dir(tmp_path / "other") / "batch-00000005.arrow",
        _state_dir(tmp_path / "ckpt") / "batch-00000005.arrow",
    )
    with pytest.raises(CommitError, match="micro-batch 5 is not the file"):
        store.state.restore_chain(7, head=store.commits.state_head(7))


def test_a_stray_snapshot_neither_replaces_nor_prunes_the_committed_chain(tmp_path):
    # A run that snapshotted 8 and died before committing it leaves a snapshot newer than the
    # committed base. Choosing the base by name took it, and pruned the real chain under it.
    ckpt = tmp_path / "ckpt"
    store = _chained(ckpt)
    CheckpointStore(str(ckpt)).state.snapshot(8, _batch(8))
    store.commit(9)  # an idle epoch: no state written, the head carried forward
    store.state.prune(9)
    head = store.commits.state_head(9)
    assert head == store.commits.state_head(7)
    assert _ids(CheckpointStore(str(ckpt)).state.restore_chain(9, head=head)) == [5, 6, 7]


def test_recovery_forgets_state_no_commit_reached(tmp_path):
    # A run that snapshotted micro-batch 0 and died before committing it: the restart
    # (in-process, on the same store) must not link its next entry to that file.
    from batcher.io.formats.streaming.checkpoint import recover

    store = CheckpointStore(str(tmp_path / "ckpt"))
    store.record_offsets(0, {0: {"offset": 4}})
    store.state.snapshot(0, _batch(0))
    assert store.state.head is not None
    assert recover(store).start_batch == 0
    assert store.state.head is None
    store.commit(0)  # the replayed epoch wrote nothing: an empty chain was committed
    assert store.commits.state_head(0) is None


def test_restored_state_carries_its_own_metadata_and_not_the_link(tmp_path):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    marked = _batch(1).replace_schema_metadata({b"watermark": b"42"})
    store.state.snapshot(1, marked)
    [restored] = store.state.restore_chain(1)
    assert restored.schema.metadata == {b"watermark": b"42"}


def test_a_chain_written_before_links_still_restores_by_name(tmp_path):
    state = _state_dir(tmp_path / "ckpt")
    state.mkdir(parents=True)
    for name, tag in (("batch-00000002.arrow", 2), ("batch-00000003.delta.arrow", 3)):
        with ipc.new_file(str(state / name), _batch(tag).schema) as writer:
            writer.write_batch(_batch(tag))
    store = CheckpointStore(str(tmp_path / "ckpt"))
    assert _ids(store.state.restore_chain(3)) == [2, 3]
    store.state.snapshot_delta(4, _batch(4))  # continues the restored chain
    store.commit(4)
    reopened = CheckpointStore(str(tmp_path / "ckpt"))
    assert _ids(reopened.state.restore_chain(4, head=reopened.commits.state_head(4))) == [2, 3, 4]


def test_a_commit_log_from_before_the_head_column_opens_and_reads_none(tmp_path):
    path = str(tmp_path / "commits.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE commits (batch_id INTEGER PRIMARY KEY, sink_token TEXT)")
    conn.execute("INSERT INTO commits VALUES (3, 'part-3')")
    conn.commit()
    conn.close()
    log = CommitLog(path)
    assert (log.last_committed(), log.sink_token(3), log.state_head(3)) == (3, "part-3", None)
    log.commit(4, "part-4", (4, 123))
    assert log.state_head(4) == (4, 123)
    log.close()


# --- the query ---------------------------------------------------------------------------


class _Crash(Exception):
    """Raised from the sink to stop a run partway, leaving its delta chain on disk."""


def _run(ckpt: Path, rows: int, crash_at: int | None = None) -> dict[int, tuple[int, int]]:
    """Fold `rows` of the rate source into 50 running groups; the last value per group.

    Fifty groups at four rows an epoch makes each epoch's delta far smaller than the state,
    so the checkpoint is a base and a chain of deltas, and groups recur so a restarted run's
    totals depend on the state it restored. A run that drains ends with a whole snapshot and
    prunes the chain under it, so `crash_at` stops the run from the sink at that micro-batch,
    before it commits, the way a killed process would.
    """
    latest: dict[int, tuple[int, int]] = {}

    def collect(table: pa.Table, batch_id: int) -> None:
        if batch_id == crash_at:
            raise _Crash(batch_id)
        out = table.to_pydict()
        for g, total, n in zip(out["g"], out["total"], out["n"], strict=True):
            latest[g] = (total, n)

    query = (
        bt.read.rate(4, num_rows=rows, pace=False)
        .with_columns(g=bt.col("value") % 50)
        .group_by("g")
        .agg(total=bt.col("value").sum(), n=bt.col("value").count())
        .write.for_each_batch(
            collect, trigger=bt.Trigger.available_now(), checkpoint=str(ckpt), output_mode="update"
        )
    )
    query.await_termination()
    return latest


@pytest.fixture
def chain(tmp_path):
    """A checkpoint killed at micro-batch 20, holding a base and a chain of deltas."""
    with option_context("streaming.checkpoint_delta_interval", 1000):
        ckpt = tmp_path / "ckpt"
        with pytest.raises(_Crash):
            _run(ckpt, 200, crash_at=20)
        files = sorted(os.listdir(_state_dir(ckpt)))
        deltas = [f for f in files if f.endswith(".delta.arrow")]
        assert len(deltas) >= 3, files
        yield ckpt, files, deltas


def _last_commit(ckpt: Path) -> int | None:
    log = CommitLog(str(ckpt / "commits.sqlite"))
    try:
        return log.last_committed()
    finally:
        log.close()


@pytest.mark.parametrize("which", ["middle delta", "newest delta", "base"])
def test_a_broken_chain_stops_recovery_and_names_the_file(tmp_path, chain, which):
    ckpt, files, deltas = chain
    victim = {"middle delta": deltas[len(deltas) // 2], "newest delta": deltas[-1]}.get(
        which, files[0]
    )
    path = _state_dir(ckpt) / victim
    kept = path.read_bytes()
    committed = _last_commit(ckpt)
    if which == "base":
        path.write_bytes(_swapped(tmp_path, victim))
    else:
        path.unlink()
    with option_context("streaming.checkpoint_delta_interval", 1000):
        with pytest.raises(CommitError, match=f"micro-batch {int(victim[6:14])} "):
            _run(ckpt, 200)
        assert _last_commit(ckpt) == committed  # nothing ran, so nothing committed

        path.write_bytes(kept)  # with the file back, the stream resumes where it stopped
        resumed = _run(ckpt, 200)
    with option_context("streaming.checkpoint_delta_interval", 1000):
        straight = _run(tmp_path / "straight", 200)
    assert resumed == straight


def _swapped(tmp_path: Path, name: str) -> bytes:
    """A valid snapshot of the same query under `name`, from a run that saw other rows."""
    other = tmp_path / "other"
    with option_context("streaming.checkpoint_delta_interval", 0), pytest.raises(_Crash):
        _run(other, 200, crash_at=3)
    [snapshot] = [f for f in os.listdir(_state_dir(other)) if not f.endswith(".delta.arrow")]
    swapped = (_state_dir(other) / snapshot).read_bytes()
    assert swapped != (_state_dir(tmp_path / "ckpt") / name).read_bytes()
    return swapped
