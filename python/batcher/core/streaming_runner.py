"""How one micro-batch gets run — the seam between the loop and where the work happens.

`StreamingQueryEngine` owns the *cadence* of a streaming query: the trigger, the batch
counter, the offset log, recovery, progress. None of that depends on whether the rows are
processed on this thread or on fifty machines. What does depend on it is the middle: read
the epoch's data, turn it into output, make it visible. That is this module's Protocol, and
it has exactly two implementations — `LocalRunner` here, and the Ray fan-out in
`dist.streaming.microbatch`. One loop, two schedulings; the streaming *semantics* are not
forked (`.claude/rules/rust-engine.md`: single-node == distributed).

The Protocol is deliberately **two-phase**, because that is what an exactly-once
micro-batch needs:

* `stage()` reads the epoch and prepares its output without publishing anything;
* `positions()` then reports where the source now stands — the engine write-aheads this;
* `publish()` makes the epoch visible atomically.

The offset write-ahead has to land *between* those two, so a crash can only ever leave an
epoch that was staged but not published — one the next run replays into an idempotent sink.
Collapsing the phases (publishing as you read) is what makes a stream at-least-once, and
what makes a distributed one commit once per *worker* instead of once per *micro-batch*.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pyarrow as pa

if TYPE_CHECKING:
    from batcher.core.streaming_query import MicroBatchProcessor
    from batcher.io.source import Source
    from batcher.plan.streaming import StateOperatorProgress
    from batcher.plan.streaming.driver_stats import DriverStats

__all__ = ["DriverRunner", "LocalRunner", "MicroBatchRunner"]


@runtime_checkable
class MicroBatchRunner(Protocol):
    """Runs one micro-batch: read it, then make it visible — as two separate steps."""

    def stage(self, batch_id: int) -> Any | None:
        """Read the epoch's data and prepare its output; None when the source is spent.

        Publishes nothing: whatever this returns is handed back to `publish` unchanged.
        """
        ...

    def positions(self) -> dict[int, dict]:
        """Per-source read positions after `stage` — what the engine write-aheads."""
        ...

    def publish(self, batch_id: int, staged: Any) -> tuple[int, int]:
        """Make the staged epoch visible; return ``(input_rows, output_rows)``."""
        ...

    def seek(self, position: dict) -> None:
        """Restore the source to a checkpointed position (recovery)."""
        ...

    def replay(self, position: dict) -> None:
        """Have the next `stage` re-read exactly the uncommitted epoch recorded at `position`."""
        ...

    def acknowledge(self) -> None:
        """Tell the source the epoch it staged is committed, so it may forget that input."""
        ...


class LocalRunner:
    """Run the micro-batch on this thread — the single-node path, unchanged.

    `stage` pulls one batch from the source iterator, `publish` runs it through the
    processor and writes the result to the sink. The processor and sink are exactly the
    ones the conductor built, so this is the same code the engine ran before the seam
    existed; it is the reference the distributed runner has to agree with.

    **An idle unbounded source is not a finished one.** `iter_batches` on a source that
    discovers its work per pass — the incremental file source, whose pass ends when the
    directory holds nothing new — returns a generator that *ends*, and this runner read
    that as end-of-stream and stopped the query. An Auto Loader stream therefore ran its
    first discovery pass, silently terminated, and never ingested another file: no error,
    no log line, a `StreamingQuery` that simply reported `is_active == False` seconds
    after it started. The distributed runner never had the bug, because it asks the
    source for work each epoch instead of holding one iterator — so single-node and
    distributed streaming disagreed about when a stream is over, which is precisely the
    divergence the one-runner-protocol exists to prevent.

    An exhausted pass now re-opens the source and waits `streaming.idle_poll_seconds`
    before looking again, exactly as `dist.streaming.microbatch` does. Only a *drain*
    trigger (`once` / `available_now`) reads an empty pass as the end — which is what
    makes it a drain — along with a stop signal or a genuinely bounded source.
    """

    __slots__ = (
        "_drain",
        "_iterator",
        "_last_token",
        "_on_pass_end",
        "_pass_yielded",
        "_predicate",
        "_processor",
        "_projection",
        "_should_stop",
        "_sink",
        "_source",
    )

    def __init__(
        self,
        source: Source,
        processor: MicroBatchProcessor,
        sink: Any,
        *,
        projection: list[str] | None = None,
        predicate: dict | None = None,
        should_stop: Callable[[], bool] | None = None,
        drain: bool = False,
        on_pass_end: Callable[[], None] | None = None,
    ) -> None:
        self._source = source
        # Called when a pass that produced rows is spent, for the engine to record where the
        # source then stands (a change feed moves its cursor only at that point).
        self._on_pass_end = on_pass_end
        # True under `Trigger.once()` / `Trigger.available_now()`: process what is
        # available and stop, rather than waiting for more. See the class docstring.
        self._drain = drain
        self._processor = processor
        self._sink = sink
        # Handed to a source that knows how to end its own poll loop. Without it, stopping a
        # query parked on an idle unbounded source did not merely take a while — `stage()`
        # sat inside `next()` waiting for data that might never come, and `stop()` blocked
        # forever joining the thread. A source that does not accept the signal is unaffected;
        # it simply keeps the old behavior.
        self._should_stop = should_stop
        attach = getattr(source, "set_stop_signal", None)
        if attach is not None and should_stop is not None:
            attach(should_stop)
        # Kyber's source pushdown for this plan, or None when there is none to push (a
        # `map_batches` pipeline, whose UDF is opaque to the optimizer).
        self._projection = projection
        self._predicate = predicate
        self._iterator: Iterator[pa.RecordBatch] | None = None
        # Whether the *current* pass has produced a batch. An exhausted pass that produced
        # rows may have more waiting behind it; one that produced none is the idle (or,
        # under a drain, the terminal) condition. See `stage`.
        self._pass_yielded = False
        # What the sink said it wrote for the last published epoch. See `last_sink_token`.
        self._last_token: str | None = None

    def stage(self, batch_id: int) -> pa.RecordBatch | None:  # noqa: ARG002
        """Pull this epoch's batch; None only when the stream is genuinely over.

        An exhausted iterator is the end of a *pass*. Whether it is also the end of the
        stream depends on the source:

        * a bounded source has one pass, so its first exhaustion is the end;
        * so does an unbounded source that does **not** declare
          `continues_across_passes` — re-opening one of those replays its rows from the
          beginning, which would write the whole stream to the sink again, forever;
        * a source that continues (an incremental directory listing, a broker) is
          re-opened. A drain trigger (`once` / `available_now`) then ends on the first
          *empty* pass, which is why `available_now` still drains a whole backlog the
          source hands over a few files at a time (`max_files_per_trigger`) instead of
          stopping after the first. Anything else waits `streaming.idle_poll_seconds`
          and looks again, so a directory-watching stream keeps ingesting for the life
          of the query.

        A pass that *did* produce rows is re-opened immediately with no wait, so a
        backlog drains at full speed and only genuine idleness costs latency.
        """
        import time

        from batcher.config import active_config
        from batcher.io.source import continues_across_passes, is_bounded

        nap = active_config().streaming.idle_poll_seconds
        resumable = not is_bounded(self._source) and continues_across_passes(self._source)
        while True:
            batch = self._next_batch()
            if batch is not None:
                self._pass_yielded = True
                return batch
            # Exhausted: every batch the source yielded has already been published and
            # committed (both precede the next stage), so a source that stages its position
            # only at the end of a pass (an HTTP cursor) may make it durable here.
            _confirm(self._source)
            if not resumable:
                return None
            # Drop the spent iterator so the next one re-runs the source's discovery.
            productive, self._iterator, self._pass_yielded = self._pass_yielded, None, False
            if productive:
                if self._on_pass_end is not None:
                    self._on_pass_end()
                continue  # more may already be waiting — look again without a wait
            if self._drain:
                return None
            if self._should_stop is not None and self._should_stop():
                return None
            time.sleep(nap)

    def _next_batch(self) -> pa.RecordBatch | None:
        """One batch from the current pass, opening the source's iterator if needed."""
        if self._iterator is None:
            # Read *through* the pushdown, exactly as `_iter_streaming` does. This was
            # `iter_batches(None)`, which decoded every column regardless of the plan's
            # projection — the batch and streaming paths disagreeing on pushdown for the
            # same pipeline. `iter_source` degrades safely: a source whose `iter_batches`
            # takes no predicate is called with the projection only, and the plan's own
            # `Filter` re-checks every batch, so correctness never depends on the source
            # honoring either.
            from batcher.io.source import iter_source

            self._iterator = iter_source(self._source, self._projection, self._predicate)
        try:
            return next(self._iterator, None)
        except BaseException:
            # A generator that raised is finished, and asking it again reads as "no more
            # data": a query that recovered from the fault would end as if it had drained.
            self._iterator = None
            raise

    def positions(self) -> dict[int, dict]:
        from batcher.io.source import is_checkpointable

        if not is_checkpointable(self._source):
            return {}
        return {0: self._source.snapshot_position()}

    def publish(self, batch_id: int, staged: pa.RecordBatch) -> tuple[int, int]:
        """Write the micro-batch's whole output as **one** sink write.

        This used to call `write_batch` once per record batch the processor returned, all
        under the same `batch_id` — and a sink's exactly-once machinery is keyed on exactly
        that id. The second write of an epoch therefore found the epoch already written and
        *dropped its rows*: a `FileStreamSink` skipped the `part-batch<id>` file that already
        existed, and a `DeltaStreamSink` found its own `(app_id, batch_id)` transaction in the
        log and committed nothing. It was invisible because a processor usually returns one
        batch — a plan whose output exceeds a morsel, or a union, returns several, and only
        then did the tail of the epoch silently vanish.

        Concatenating first is also the cheaper spelling: one table, one write, one commit.
        """
        out = self._processor.process(staged)
        rows = [b for b in out if b.num_rows]
        if not rows and out and getattr(self._processor, "replaces_output", False):
            # An emptied `complete` snapshot is still the answer: write it, typed, so the
            # sink replaces what it held rather than keeping the previous trigger's rows.
            rows = out[:1]
        emitted = sum(b.num_rows for b in rows)
        self._last_token = None
        if rows:
            self._last_token = self._sink.write_batch(batch_id, pa.Table.from_batches(rows))
        return staged.num_rows, emitted

    def acknowledge(self) -> None:
        """Let the source forget the input of the epoch just committed.

        Not part of `publish`: a source acknowledged at publish could forget its input while
        a crash before the commit still had to replay it, and that epoch was lost.
        """
        _confirm(self._source)

    def last_sink_token(self) -> str | None:
        """What the sink reported writing for the epoch just published, if anything.

        Every `StreamSink` returns one — a `part-batch` path, a Delta
        ``(app_id, batch_id)`` marker, a `foreach_batch:{id}` receipt — and the commit log
        has a `sink_token` column to record it in. Nothing carried the value between them,
        so the column was NULL for every row ever written: the log could say *that* a batch
        committed and never *what* the sink did for it, which is the difference between a
        recoverable audit trail and a row of batch ids.
        """
        return self._last_token

    def seek(self, position: dict) -> None:
        from batcher.io.source import is_checkpointable

        if is_checkpointable(self._source):
            self._source.seek(position)
        # A source recovering into the middle of a run restarts its iterator from the
        # restored position — the old generator still holds the pre-crash cursor.
        self._iterator = None

    def replay(self, position: dict) -> None:
        """Pass the uncommitted epoch's position to a source that can serve it again."""
        replay = getattr(self._source, "replay", None)
        if replay is not None:
            replay(position)
        self._iterator = None

    # --- delegated to the processor (the engine discovers these by duck-typing) ---
    def finalize(self) -> list[pa.RecordBatch]:
        finalize: Callable[[], list[pa.RecordBatch]] | None = getattr(
            self._processor, "finalize", None
        )
        return finalize() if finalize is not None else []

    def emit_final(self, batch_id: int, rows: list[pa.RecordBatch]) -> str | None:
        """Write an end-of-stream flush as one sink write; return the sink's receipt for it.

        One write for every batch of the flush, for the reason `publish` gives: the sink's
        exactly-once check is keyed on `batch_id`, so a second write under it is dropped.
        """
        return self._sink.write_batch(batch_id, pa.Table.from_batches(rows))

    def snapshot_state(self) -> pa.RecordBatch | None:
        snap = getattr(self._processor, "snapshot_state", None)
        return snap() if snap is not None else None

    def snapshot_delta(self) -> pa.RecordBatch | None:
        """Take this epoch's changelog entry, when the processor offers one.

        Forwarded rather than assumed, and only forwarded at all for a processor that
        defines it: a delta chain cannot express a *removal*, so a processor that evicts
        (the windowed aggregate, keyed state with expiry) must keep whole snapshots or
        recovery would resurrect what it evicted. The engine reads this off the runner, so
        without the forward the incremental path was simply never reached — which is a
        silent loss of the optimization rather than a wrong answer, and therefore worth a
        test that asserts a delta is actually written.
        """
        delta = getattr(self._processor, "snapshot_delta", None)
        return delta() if delta is not None else None

    def snapshot_state_parts(self) -> Any:
        """The processor's whole state as a stream of parts, when it can hold state on disk.

        Forwarded only for a processor that defines it. `snapshot_state` reports the
        *resident* state, which is the whole story until a fold spills and a silent loss of
        the rest afterwards — so a spillable processor offers this instead and the engine
        prefers it.
        """
        parts = getattr(self._processor, "snapshot_state_parts", None)
        return None if parts is None else parts()

    def restore_state(self, state: pa.RecordBatch) -> None:
        restore = getattr(self._processor, "restore_state", None)
        if restore is not None:
            restore(state)

    def restore_state_parts(self, parts: list[pa.RecordBatch]) -> None:
        """Rebuild the processor's state from a multi-part snapshot."""
        restore = getattr(self._processor, "restore_state_parts", None)
        if restore is not None:
            restore(parts)
            return
        # A processor that never spills was never given more than one part.
        self.restore_state(parts[0])

    def restore_state_chain(self, states: list[pa.RecordBatch]) -> None:
        """Rebuild the processor's state from a base snapshot plus the deltas after it."""
        chain = getattr(self._processor, "restore_state_chain", None)
        if chain is not None:
            chain(states)
            return
        # A processor that cannot combine partials should never have been given a chain —
        # only one that offers `snapshot_delta` gets deltas written for it. Restoring the
        # base alone is the safe reading if that ever stops holding: it under-counts, which
        # a re-read of the uncommitted epoch partly repairs, where applying partials to a
        # processor that cannot merge them would corrupt the state outright.
        self.restore_state(states[0])

    def has_state(self) -> bool:
        return getattr(self._processor, "snapshot_state", None) is not None

    def close(self) -> None:
        """Release whatever the processor is holding open. Idempotent.

        A spilling fold owns a scratch directory, which is the same lifetime problem the
        sink and the checkpoint store already have here: a driver that starts and stops
        queries — a scheduler, a notebook, a test suite — otherwise leaves one directory of
        spilled state behind per query, and the only symptom is scratch that slowly fills a
        disk.
        """
        close = getattr(self._processor, "close", None)
        if close is not None:
            close()


class DriverRunner:
    """Run a micro-batch produced by a *driver*, not staged from one source.

    Some streaming operators are not "read a batch, transform it, write it": the
    stream-stream interval join reads from **two** sources, buffers both, and decides on
    its own when a pair (or an unmatched row) may be emitted. Its output is already the
    query's output, so there is nothing for a processor to do — but there was also no way
    to send it to a sink, because the only runner in existence staged from exactly one
    source. A stream-stream join could therefore only ever be consumed by
    `iter_batches()`, which the cookbook called the sharpest edge in the streaming story.

    This runner closes that gap: the conductor hands it the driver's iterator, and each
    batch the driver yields becomes one micro-batch. Everything else — the trigger, the
    progress record, the sink's exactly-once check, the listener events — is the engine's,
    unchanged.

    **It reports no source position, and that is a real limitation rather than an
    oversight.** A stream-stream join's state is two buffers plus two watermarks, none of
    which is offset-addressable; snapshotting them is a separate piece of work. So a query
    on this runner has no checkpoint to resume from, and the conductor refuses a
    `checkpoint=` rather than accepting one that would silently restart from scratch.
    """

    __slots__ = ("_batches", "_last_token", "_sink", "_stats")

    def __init__(
        self, batches: Iterator[pa.RecordBatch], sink: Any, stats: DriverStats | None = None
    ) -> None:
        self._batches = batches
        self._sink = sink
        self._last_token: str | None = None
        # What the driver read and holds, reported through the source read path and each
        # driver operator (`plan.streaming.driver_stats`). None reports emitted rows only.
        self._stats = stats

    def stage(self, batch_id: int) -> pa.RecordBatch | None:  # noqa: ARG002
        """The driver's next output batch, or None once it has finished.

        The driver observes the stop signal through its own sources, so an exhausted
        iterator here means "the driver is done" for either reason.
        """
        return next(self._batches, None)

    def positions(self) -> dict[int, dict]:
        """No checkpointable position — see the class docstring."""
        return {}

    def publish(self, batch_id: int, staged: pa.RecordBatch) -> tuple[int, int]:
        """Write the driver's batch to the sink; report rows read and rows written.

        The rows read are what the driver pulled from its unbounded sources since the last
        publish. It used to report its *output* as its input, so a join that matched one
        row in ten thousand said it had read one.
        """
        self._last_token = self._sink.write_batch(batch_id, pa.Table.from_batches([staged]))
        read = staged.num_rows if self._stats is None else self._stats.take_source_rows()
        return read, staged.num_rows

    def state_metrics(self) -> tuple[StateOperatorProgress, ...]:
        """The driver operators' retained state: join buffers, open sessions, seen keys."""
        return () if self._stats is None else self._stats.operators()

    def last_sink_token(self) -> str | None:
        """What the sink reported writing for the epoch just published."""
        return self._last_token

    def seek(self, position: dict) -> None:  # noqa: ARG002 - protocol signature
        """Unreachable: a query on this runner has no checkpoint to recover from."""
        raise AssertionError("a driver-produced stream has no checkpointable position")

    def replay(self, position: dict) -> None:
        """Unreachable, for the same reason as `seek`, which raises its error."""
        self.seek(position)

    def acknowledge(self) -> None:
        """Nothing to do: the driver's sources keep no acknowledged position."""


def _confirm(source: Source) -> None:
    """Tell a source its staged position is now durable (see `IncrementalFileSource`).

    A source whose read position lives in its *own* durable store — rather than in the
    offset log — may only advance that store once the epoch it read is published. Sources
    that keep no such state (a broker: the log holds the offsets) do not define `confirm`
    and are unaffected.
    """
    confirm = getattr(source, "confirm", None)
    if confirm is not None:
        confirm()
