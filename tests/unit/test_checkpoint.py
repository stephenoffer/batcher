"""Workstream D — the checkpoint offset/commit logs and recovery decision (unit)."""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.io.formats.streaming.checkpoint import CheckpointStore, recover

pytestmark = pytest.mark.unit


def test_offset_and_commit_logs_round_trip(tmp_path):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    store.record_offsets(0, {0: {"value": 5}})
    store.record_offsets(1, {0: {"value": 10}})
    store.commit(0, "tok0")
    assert store.offsets.latest_batch() == 1
    assert store.commits.last_committed() == 0
    assert store.commits.is_committed(0) and not store.commits.is_committed(1)
    assert store.offsets.position_at(1) == {0: {"value": 10}}


def test_prune_logs_bounds_logs_but_preserves_recovery(tmp_path):
    # A long-running stream must not grow offsets/commits one row per micro-batch forever.
    # The sweep is *amortized* (`_PRUNE_EVERY` batches, not every commit): running two extra
    # DELETEs and two extra fsyncs per epoch to remove a single row cost a low-latency trigger
    # more than the growth it prevents, and the property that matters is that the logs stay
    # bounded by a small constant — not that they hold exactly one row. Recovery, which reads
    # only the last committed batch's offsets and the commit maximum, is intact either way.
    from batcher.io.formats.streaming.checkpoint.store import _PRUNE_EVERY

    total = _PRUNE_EVERY * 2 + 5
    store = CheckpointStore(str(tmp_path / "ckpt"))
    for b in range(total):
        store.record_offsets(b, {0: {"value": (b + 1) * 5}})
        store.commit(b)
        store.prune_logs(b)  # keep_through = last committed batch
    store.record_offsets(total, {0: {"value": (total + 1) * 5}})  # in-flight, uncommitted

    rows = store.offsets._conn.execute("SELECT COUNT(*) FROM offsets").fetchone()[0]
    assert rows <= _PRUNE_EVERY + 2  # bounded by the stride, not by the stream's lifetime
    assert store.offsets.position_at(0) == {}  # the earliest rows are long gone
    last = total - 1
    assert store.offsets.position_at(last) == {0: {"value": (last + 1) * 5}}
    assert store.commits.last_committed() == last

    plan = recover(store)
    assert plan.start_batch == total  # first uncommitted
    assert plan.seek == {0: {"value": (last + 1) * 5}}  # the last committed batch's position


def test_recover_fresh_query(tmp_path):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    plan = recover(store)
    assert plan.start_batch == 0 and plan.seek == {} and plan.state is None


def test_recover_resumes_after_last_commit(tmp_path):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    for b in range(3):
        store.record_offsets(b, {0: {"value": (b + 1) * 5}})
        store.commit(b)
    # An in-flight (recorded but uncommitted) batch 3.
    store.record_offsets(3, {0: {"value": 20}})
    plan = recover(store)
    assert plan.start_batch == 3  # first uncommitted
    assert plan.seek == {0: {"value": 15}}  # position recorded at the last commit (b=2)
    # The in-flight batch's own write-ahead, so the replay can read exactly that input.
    assert plan.replay == {0: {"value": 20}}


@pytest.mark.parametrize("committed", [0, None], ids=["after-a-commit", "before-any"])
def test_recover_replays_nothing_but_a_staged_batch(tmp_path, committed):
    """No write-ahead for the next batch means nothing was staged; a flush reads no input."""
    store = CheckpointStore(str(tmp_path / "ckpt"))
    if committed is not None:
        store.record_offsets(committed, {0: {"value": 5}})
        store.commit(committed)
        assert recover(store).replay == {}
    flush = 0 if committed is None else committed + 1
    store.record_offsets(flush, {0: {"value": 9}}, finalize=True)
    plan = recover(store)
    assert plan.pending_finalize and plan.replay == {}


def test_state_snapshot_round_trip(tmp_path):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    state = pa.record_batch({"k": [1, 2], "s": [10, 20]})
    store.record_offsets(4, {0: {"value": 99}})
    store.snapshot_state(4, state)
    store.commit(4)
    restored = store.state.restore(4)
    assert restored.to_pydict() == {"k": [1, 2], "s": [10, 20]}
    # recover() restores the snapshot taken at the last committed batch.
    assert recover(store).state.to_pydict() == {"k": [1, 2], "s": [10, 20]}
