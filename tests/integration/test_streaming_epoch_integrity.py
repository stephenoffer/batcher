"""Micro-batch epoch integrity: one sink write per epoch, and no id collisions on restart.

Both contracts here failed *silently* and only on a plan shape or a lifecycle step that the
existing suite did not combine. They are pinned against fakes rather than a live sink so the
sink's exactly-once check — which is what actually swallowed the rows — is visible.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.core.streaming_query import StreamingQueryEngine
from batcher.core.streaming_runner import LocalRunner
from batcher.io.formats.streaming.checkpoint.store import CheckpointStore
from batcher.plan.streaming import Trigger


class _IdempotentSink:
    """A sink keyed on `batch_id`, the way `FileStreamSink` and `DeltaStreamSink` are.

    A second write under an id it has already seen is *dropped*, exactly as a `part-batch`
    file that already exists is skipped and a recorded `(app_id, batch_id)` Delta transaction
    commits nothing.
    """

    def __init__(self) -> None:
        self.written: dict[int, pa.Table] = {}
        self.dropped: list[int] = []

    def open(self) -> None:
        pass

    def write_batch(self, batch_id: int, table: pa.Table) -> str | None:
        if batch_id in self.written:
            self.dropped.append(batch_id)
            return f"already:{batch_id}"
        self.written[batch_id] = table
        return f"ok:{batch_id}"

    def close(self) -> None:
        pass

    def rows(self) -> list[int]:
        out: list[int] = []
        for table in self.written.values():
            out.extend(table.column("a").to_pylist())
        return sorted(out)


class _SplittingProcessor:
    """A processor whose epoch output is several record batches — a plan wider than a
    morsel, or a union, produces exactly this."""

    def process(self, batch: pa.RecordBatch) -> list[pa.RecordBatch]:
        values = batch.column("a").to_pylist()
        return [pa.record_batch({"a": [v]}) for v in values]


class _FiniteSource:
    bounded = True

    def __init__(self, batches: list[pa.RecordBatch]) -> None:
        self._batches = batches

    def schema(self) -> pa.Schema:
        return self._batches[0].schema

    def row_count(self) -> int | None:
        return sum(b.num_rows for b in self._batches)

    def read(self, projection=None):
        return list(self._batches)

    def iter_batches(self, projection=None):
        yield from self._batches


def test_an_epoch_whose_output_is_several_batches_is_written_once_and_whole():
    """Each output batch used to be a separate `write_batch` under the *same* `batch_id`, so
    the sink's own exactly-once check dropped everything after the first."""
    sink = _IdempotentSink()
    source = _FiniteSource([pa.record_batch({"a": [1, 2, 3]})])
    runner = LocalRunner(source, _SplittingProcessor(), sink)

    staged = runner.stage(0)
    consumed, emitted = runner.publish(0, staged)

    assert (consumed, emitted) == (3, 3)
    assert sink.dropped == []
    assert sink.rows() == [1, 2, 3]


def test_an_epoch_with_no_output_writes_nothing():
    class _Dropping:
        def process(self, batch):
            return [pa.record_batch({"a": pa.array([], type=pa.int64())})]

    sink = _IdempotentSink()
    source = _FiniteSource([pa.record_batch({"a": [1, 2]})])
    runner = LocalRunner(source, _Dropping(), sink)
    assert runner.publish(0, runner.stage(0)) == (2, 0)
    assert sink.written == {}


# --------------------------------------------------------------------------
# The end-of-stream flush must claim the batch id it wrote under.
# --------------------------------------------------------------------------
class _FlushingProcessor:
    """Emits nothing per micro-batch and one batch at end-of-stream — the shape of a
    windowed aggregate whose windows are all still open when the query stops."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def process(self, batch: pa.RecordBatch) -> list[pa.RecordBatch]:
        self.seen.extend(batch.column("a").to_pylist())
        return []

    def finalize(self) -> list[pa.RecordBatch]:
        return [pa.record_batch({"a": list(self.seen)})] if self.seen else []

    def snapshot_state(self) -> pa.RecordBatch | None:
        return pa.record_batch({"a": list(self.seen)})

    def restore_state(self, state: pa.RecordBatch) -> None:
        self.seen = list(state.column("a").to_pylist())


class _Checkpointable(_FiniteSource):
    """A finite source with a resume position, so the engine exercises the checkpoint path."""

    def __init__(self, batches):
        super().__init__(batches)
        self._at = 0

    def iter_batches(self, projection=None):
        for i, b in enumerate(self._batches):
            if i < self._at:
                continue
            self._at = i + 1
            yield b

    def snapshot_position(self) -> dict:
        return {"at": self._at}

    def seek(self, position: dict) -> None:
        self._at = int(position.get("at", 0))


def _run(sink, source, processor, checkpoint):
    """Start a query and wait for it to drain. `checkpoint` may be a store or a location."""
    if isinstance(checkpoint, str):
        checkpoint = CheckpointStore(checkpoint)
    engine = StreamingQueryEngine(
        name="flush-test",
        source=source,
        sink=sink,
        processor=processor,
        trigger=Trigger.available_now(),
        output_mode="append",
        checkpoint=checkpoint,
    )
    engine.start()
    assert engine.await_termination(30) is True
    return engine


def test_the_final_flush_claims_its_batch_id_so_a_restart_is_not_swallowed(tmp_path):
    """The flush wrote under the id the next micro-batch would take and recorded no commit,
    so recovery resumed at that same id — and the restarted query's very first epoch hit the
    sink's idempotency check against the *previous run's flush*, dropping the whole epoch."""
    sink = _IdempotentSink()
    location = str(tmp_path / "ckpt")
    first = _run(
        sink,
        _Checkpointable([pa.record_batch({"a": [1, 2]})]),
        _FlushingProcessor(),
        CheckpointStore(location),
    )
    flushed_at = max(sink.written)
    assert sink.rows() == [1, 2]

    # The flush's batch id is committed, so recovery starts strictly after it. A new store
    # over the same directory is what a restart opens — the query's own store is closed with
    # its loop, so nothing outlives the query holding its connections.
    reopened = CheckpointStore(location)
    assert reopened.commits.is_committed(flushed_at)
    assert first._batches == flushed_at + 1
    reopened.close()

    # The restarted query replays the same topic and resumes after the checkpointed batch.
    replayed = _Checkpointable([pa.record_batch({"a": [1, 2]}), pa.record_batch({"a": [3, 4]})])
    second = _run(sink, replayed, _FlushingProcessor(), CheckpointStore(location))
    assert sink.dropped == []  # nothing collided with the previous run's flush
    assert {3, 4} <= set(sink.rows())  # the epoch after the restart really landed
    assert second._batches > flushed_at + 1


def test_a_query_with_nothing_to_flush_records_only_the_drain(tmp_path):
    """One epoch of rows, then the drain's terminal checkpoint — and no flush batch, because
    a stateless processor has nothing left open when the source is spent."""

    class _Plain:
        def process(self, batch):
            return [batch]

    sink = _IdempotentSink()
    location = str(tmp_path / "ckpt")
    engine = _run(sink, _Checkpointable([pa.record_batch({"a": [7]})]), _Plain(), location)
    assert sink.rows() == [7]
    assert engine._batches == 2  # batch 0 carried the rows, batch 1 is the drain marker

    store = CheckpointStore(location)
    # The drain marker records where the source finally stood, so recovery resumes *after*
    # the window rather than replaying it.
    assert store.offsets.position_at(1) == {0: {"at": 1}}
    assert store.commits.is_committed(1)
    store.close()


# --------------------------------------------------------------------------
# Checkpoint log pruning is amortized but still bounded.
# --------------------------------------------------------------------------
def test_log_pruning_is_amortized_and_still_bounds_the_logs(tmp_path):
    """Pruning per commit cost two extra `DELETE`s and two fsyncs an epoch to remove a single
    row. The property that matters is that the logs stay bounded, not that they hold one row."""
    from batcher.io.formats.streaming.checkpoint.store import _PRUNE_EVERY

    store = CheckpointStore(str(tmp_path / "ckpt"))
    for batch_id in range(_PRUNE_EVERY * 3):
        store.record_offsets(batch_id, {0: {"at": batch_id}})
        store.commit(batch_id)
        store.prune_logs(batch_id)

    rows = store.offsets._conn.execute("SELECT COUNT(*) FROM offsets").fetchone()[0]
    assert 0 < rows <= _PRUNE_EVERY + 1  # bounded by the stride, not by the query's lifetime
    # The last committed batch's position is what recovery reads, and it survived every sweep.
    last = _PRUNE_EVERY * 3 - 1
    assert store.offsets.position_at(last) == {0: {"at": last}}
    assert store.commits.last_committed() == last


@pytest.mark.parametrize("log", ["offsets", "commits"])
def test_the_checkpoint_logs_run_in_write_ahead_mode(tmp_path, log):
    store = CheckpointStore(str(tmp_path / "ckpt"))
    conn = getattr(store, log)._conn
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


# --------------------------------------------------------------------------
# A crash inside the final flush must not hand its batch id to new data.
# --------------------------------------------------------------------------
class _EchoAndFlush:
    """Emits each epoch's rows and, at end of stream, one summary row of what it holds —
    the shape of a windowed aggregate that publishes closed windows as it goes and flushes
    the still-open ones when the query stops. The flush empties the state, as it does there."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def process(self, batch: pa.RecordBatch) -> list[pa.RecordBatch]:
        self.seen.extend(batch.column("a").to_pylist())
        return [batch]

    def finalize(self) -> list[pa.RecordBatch]:
        if not self.seen:
            return []
        out, self.seen = [pa.record_batch({"a": [100 + sum(self.seen)]})], []
        return out

    def snapshot_state(self) -> pa.RecordBatch | None:
        return pa.record_batch({"a": pa.array(self.seen, type=pa.int64())})

    def restore_state(self, state: pa.RecordBatch) -> None:
        self.seen = list(state.column("a").to_pylist())


class _Crash(Exception):
    pass


class _CrashOnCommit(CheckpointStore):
    """A store whose commit of one batch id never happens — the process died first."""

    __slots__ = ("_crash_at",)

    def __init__(self, location: str, crash_at: int) -> None:
        super().__init__(location)
        self._crash_at = crash_at

    def commit(self, batch_id: int, sink_token: str | None = None) -> None:
        if batch_id == self._crash_at:
            raise _Crash(batch_id)
        super().commit(batch_id, sink_token)


def test_a_crash_between_the_final_flush_and_its_commit_loses_nothing(tmp_path):
    """The flush reached the sink before anything was logged for its id, so a crash before
    the commit left recovery resuming *at* that id with no idea it was taken. The restarted
    query's first epoch of new data was staged under it and the idempotent sink skipped it
    as a duplicate — those rows were never written. The flush is now write-ahead logged as
    one, and recovery finishes it under its own id before staging anything new."""
    sink = _IdempotentSink()
    location = str(tmp_path / "ckpt")
    # Batch 0 carries the rows, batch 1 is the drain marker, batch 2 is the flush.
    engine = StreamingQueryEngine(
        name="flush-crash",
        source=_Checkpointable([pa.record_batch({"a": [1, 2]})]),
        sink=sink,
        processor=_EchoAndFlush(),
        trigger=Trigger.available_now(),
        output_mode="append",
        checkpoint=_CrashOnCommit(location, crash_at=2),
    )
    engine.start()
    with pytest.raises(_Crash):
        engine.await_termination(30)
    assert sink.rows() == [1, 2, 103]  # the flush reached the sink; its commit did not

    replayed = _Checkpointable([pa.record_batch({"a": [1, 2]}), pa.record_batch({"a": [3, 4]})])
    _run(sink, replayed, _EchoAndFlush(), CheckpointStore(location))

    # The epoch after the restart landed, the replayed flush was the only repeat the sink
    # absorbed, and the open windows were flushed once — not again inside a later flush.
    assert sink.rows() == [1, 2, 3, 4, 103, 107]
    assert sink.dropped == [2]


# --------------------------------------------------------------------------
# A flush of several batches is one epoch (ST07).
# --------------------------------------------------------------------------
class _TwoFinalBatches(_EchoAndFlush):
    """Emits nothing per epoch and, at end of stream, one batch per value it holds — a flush
    of more open windows than one batch carries. The flush empties the state."""

    def process(self, batch: pa.RecordBatch) -> list[pa.RecordBatch]:
        self.seen.extend(batch.column("a").to_pylist())
        return []

    def finalize(self) -> list[pa.RecordBatch]:
        out = [pa.record_batch({"a": [100 + v]}) for v in self.seen]
        self.seen = []
        return out


def test_a_flush_of_two_batches_persists_both_under_one_id(tmp_path):
    """Each final batch was its own `write_batch` under the flush's one id, so the sink's
    exactly-once check kept the first and dropped the second: half the open windows lost."""
    sink = _IdempotentSink()
    engine = _run(
        sink, _Checkpointable([pa.record_batch({"a": [1, 2]})]), _TwoFinalBatches(), str(tmp_path)
    )
    flush_id = engine._batches - 1
    assert sink.dropped == []
    assert sink.written[flush_id].column("a").to_pylist() == [101, 102]


def test_replaying_a_two_batch_flush_duplicates_neither(tmp_path):
    sink = _IdempotentSink()
    location = str(tmp_path / "ckpt")
    # Batch 0 carries no output, batch 1 is the drain marker, batch 2 is the flush.
    engine = StreamingQueryEngine(
        name="two-batch-flush",
        source=_Checkpointable([pa.record_batch({"a": [1, 2]})]),
        sink=sink,
        processor=_TwoFinalBatches(),
        trigger=Trigger.available_now(),
        output_mode="append",
        checkpoint=_CrashOnCommit(location, crash_at=2),
    )
    engine.start()
    with pytest.raises(_Crash):
        engine.await_termination(30)
    assert sink.rows() == [101, 102]  # the whole flush reached the sink; its commit did not

    _run(sink, _Checkpointable([pa.record_batch({"a": [1, 2]})]), _TwoFinalBatches(), location)
    # Recovery re-ran the flush under its own id as one write, which the sink absorbed whole.
    assert sink.rows() == [101, 102]
    assert sink.dropped == [2]
