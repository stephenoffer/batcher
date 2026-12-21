"""The worker pool itself: dynamic batching, OOM survival, and bounded dispatch.

The engine's `map_batches` runs a Python callback per batch, but reloads nothing:
for model inference you want the expensive resource (the model, the tokenizer, the
GPU context) loaded **once per worker** and reused across batches. `InferencePool`
does that — a fixed pool of workers, each built once from a factory, fed
dynamically-sized batches and run concurrently while preserving input order.

Batching is dynamic: a latency PID retunes the batch size between calls, applied
over whole Arrow batches for the actor-pool path. Workers receive whole
`pyarrow.RecordBatch`es — never per-row Python — so the control plane never touches
a tuple in the hot path.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Full, Queue
from typing import TYPE_CHECKING, Any, NamedTuple

from batcher._internal.errors import PlanError
from batcher._internal.mathx import clamp
from batcher.config import active_config
from batcher.ml.inference.oom import OomEvent, _run_with_oom_retry
from batcher.plan.types import logical_bytes

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["InferencePool", "Worker", "WorkerFactory"]

#: Poll interval for the prefetch thread's stop-aware blocking `put`. A thread parked on a
#: full queue must still notice that the consumer went away, or it outlives the query holding
#: the source open. Matches `ml.pipeline`'s interval, which exists for the same reason.
_POLL_S = 0.05
#: How long to wait for the prefetch thread at teardown. It is woken by the drained slot, so
#: this bounds a pathological case rather than the normal one.
_JOIN_S = 5.0

Worker = Callable[["pa.RecordBatch"], "pa.RecordBatch"]
"""Transforms one whole batch (e.g. runs a model forward pass over its columns)."""

WorkerFactory = Callable[[], Worker]
"""Builds a `Worker`, called exactly once per pool slot so the model loads once."""

#: A dispatched batch's output, its latency, and the out-of-memory ladder it needed, if any.
_Done = tuple["pa.RecordBatch", float, "OomEvent | None"]


class _Cut(NamedTuple):
    """One batch cut from the buffer, with what its completion may later be credited to."""

    pieces: list[pa.RecordBatch]
    #: The target version the cut was made under. See `_DynamicBatcher`.
    version: int
    #: Cut at the size the batcher chose, in one piece. The stream's short remainder and the
    #: pieces of a cut split at Arrow's offset limit ran at sizes nobody chose, so their time
    #: is no measurement of the size the controller holds.
    whole: bool


class _Sent(NamedTuple):
    """A dispatched batch as it left: the rows it carried and the cut it came from."""

    rows: int
    version: int
    whole: bool


class _DynamicBatcher:
    """Hold the rows not yet sent, and cut each batch from them only when it is about to be sent.

    The buffer is touched only by the consumer thread that drives `run`, but **`target` is
    written by whichever worker thread hit an out-of-memory** (`InferencePool._note_oom` lowers
    it so the next batch is built smaller). That single cross-thread field is enough to corrupt
    the output if it is read more than once inside one cut, so `take` reads it once.

    A batch is cut **lazily**: `run` waits for a free slot first and only then calls `take`, so
    the cut uses the target as it stands when the batch leaves. Cutting every whole batch the
    buffer held the moment an input arrived meant that a batch cut before an out-of-memory was
    sent afterwards at the size that had just failed, however long it had waited for its slot.

    `max_bytes` bounds a batch by its bytes as well as its rows, so a target sized for narrow
    rows does not buffer and send wide ones by the hundred megabytes. The width is the buffered
    rows' *logical* size, not what their slices retain: the batch the worker receives is a
    combined copy of exactly those rows, while the parent an input slice pins would otherwise
    be charged again on every cut and shrink each one toward a single row.

    The target carries a **version**, bumped whenever its value changes, and each cut records
    the version it was made under. With several batches in flight, one cut at an old size can
    finish after a controller has moved on, and crediting it to the size held now credited a
    measurement of one size to another. The pair is one field, so a cut can never pair a
    target with a version from a write that landed between two reads.
    """

    def __init__(self, target: int, *, min_rows: int = 1, max_bytes: int | None = None) -> None:
        import pyarrow as pa

        self._pa = pa
        self._state = (max(1, target), 0)  # (target, version), written as one
        self._min_rows = max(1, min_rows)
        self._max_bytes = max_bytes
        self._buf: list[pa.RecordBatch] = []
        self._rows = 0
        self._bytes = 0

    @property
    def target(self) -> int:
        """The size the next cut is made at, before any byte bound."""
        return self._state[0]

    @property
    def version(self) -> int:
        """Bumped each time the target changes value."""
        return self._state[1]

    def set_target(self, target: int) -> None:
        """Retarget the cutting, under the pool's controller lock (from a worker after an OOM)."""
        current, version = self._state
        if max(1, target) != current:
            self._state = (max(1, target), version + 1)

    def add(self, batch: pa.RecordBatch) -> None:
        """Buffer an input batch. Nothing is cut until `take`."""
        if batch.num_rows == 0:
            return
        self._buf.append(batch)
        self._rows += batch.num_rows
        if self._max_bytes is not None:
            self._bytes += logical_bytes(batch)

    def ready(self, final: bool) -> bool:
        """Whether a whole batch is buffered, or, once the input has ended, any rows at all."""
        return self._rows > 0 and (final or self._cut_rows(self.target) <= self._rows)

    def take(self, final: bool) -> _Cut:
        """Cut the next batch at the target as it stands now.

        Returns:
            The batch, as one piece unless it crosses Arrow's 32-bit offset limit, and the
            version it was cut under. No pieces when the target rose past what is buffered
            while the caller waited and the input has not ended: the caller then reads more
            input before cutting.
        """
        target, version = self._state  # ONE read of the pair another thread writes
        chosen = rows = self._cut_rows(target)
        if rows > self._rows:
            if not final:
                return _Cut([], version, whole=False)
            rows = self._rows
        table = self._pa.Table.from_batches(self._buf)
        self._buf = [b for b in table.slice(rows).to_batches() if b.num_rows]
        self._rows -= rows
        if self._max_bytes is not None:
            self._bytes = sum(logical_bytes(b) for b in self._buf)
        # `combine_chunks()` splits into MULTIPLE batches at the 32-bit offset limit, so a
        # target-row slice of large binary/string/list data is not always one batch. Keep
        # every piece: taking `[0]` here silently dropped rows for exactly the wide inference
        # outputs `_run_with_oom_retry` documents at the top of this module.
        pieces = table.slice(0, rows).combine_chunks().to_batches()
        return _Cut(pieces, version, whole=rows == chosen and len(pieces) == 1)

    def _cut_rows(self, target: int) -> int:
        """Rows in the next batch: `target`, fewer if that many would pass `max_bytes`."""
        rows = max(1, target)
        if self._max_bytes is not None and self._bytes > 0:
            by_bytes = self._max_bytes * self._rows // self._bytes
            rows = max(self._min_rows, min(rows, by_bytes))
        return rows


class _LatencyController:
    """PID over relative latency error → target batch rows.

    Scale-free, anti-windup, and bounds-clamped.
    """

    def __init__(self, target_ms: float, min_rows: int, max_rows: int, initial: int) -> None:
        self._target = target_ms
        self._min = max(1, min_rows)
        self._max = max(self._min, max_rows)
        self._cur = float(min(max(initial, self._min), self._max))
        self._pid = active_config().pid  # gains/clamps from the shared PIDConfig
        self._integral = 0.0
        self._prev = 0.0

    def update(self, observed_ms: float) -> int:
        if observed_ms != observed_ms or observed_ms < 0 or self._target <= 0:  # NaN guard
            return self.current()
        pid = self._pid
        error = (self._target - observed_ms) / self._target
        self._integral = clamp(self._integral + error, -pid.integral_clamp, pid.integral_clamp)
        derivative = error - self._prev
        self._prev = error
        raw = pid.kp * error + pid.ki * self._integral + pid.kd * derivative
        adjustment = clamp(raw, -pid.max_step_fraction, pid.max_step_fraction)
        self._cur = min(float(self._max), max(float(self._min), self._cur * (1.0 + adjustment)))
        return self.current()

    def current(self) -> int:
        return int(min(self._max, max(self._min, round(self._cur))))


class InferencePool:
    """Run a stateful per-batch transform across a fixed worker pool.

    Each worker is built once from `worker_factory` (so a model loads once per
    worker, not once per batch) and reused for every batch it handles. Inputs are
    re-chunked to `target_batch_rows` and dispatched concurrently; results are
    yielded in input order. When `target_latency_ms` is set, the batch size is
    retuned online toward that per-batch latency.

    Examples:
        .. doctest::

            >>> from batcher.ml import InferencePool  # doctest: +SKIP
            >>> def make_worker():  # doctest: +SKIP
            ...     model = load_model()  # once per worker
            ...     return lambda batch: model(batch)
            >>> pool = InferencePool(make_worker, num_workers=4)  # doctest: +SKIP
            >>> for out in pool.run(ds.iter_batches()):  # doctest: +SKIP
            ...     ...

    Args:
        worker_factory: zero-arg callable returning a `Worker`; invoked exactly
            `num_workers` times.
        num_workers: pool size (clamped to >= 1).
        target_batch_rows: rows per dispatched batch, clamped into the row bounds. Under
            the throughput objective a learned size replaces it as the starting point.
        target_latency_ms: if set, dynamically retune the batch size toward this
            per-batch latency.
        min_batch_rows / max_batch_rows: bounds on every dispatched batch, from the first,
            under every objective. A batch that runs out of device memory sets a lower
            ceiling for the rest of the run, which never goes below `min_batch_rows`.
        max_batch_bytes: if set, also cut a batch short of its row target once its rows
            reach this many bytes, never below `min_batch_rows`. For wide rows, such as
            decoded images, whose width a row target alone cannot see. None bounds by rows only.
        max_inflight: cap on submitted-but-unyielded batches, which bounds resident
            memory to the pool rather than the dataset. Defaults to ``num_workers * 4``.
        prefetch: how many source batches to pull ahead on a background thread, so the
            model is fed while the source is still producing. Set to 0 to pull the source
            inline, which is what happened before this existed.
        learned_hub / learned_signature: opt into the persistent batch-size warm-start
            (throughput objective) — the pool records its plateau under `learned_signature`
            in the `MetadataHub` so the next run of the same job starts near the tuned size
            instead of cold-climbing again. Both default to None (the pure hill-climb).

    Raises:
        PlanError: If `min_batch_rows` is below 1 or above `max_batch_rows`, or
            `max_batch_bytes` is below 1.
    """

    def __init__(
        self,
        worker_factory: WorkerFactory,
        *,
        num_workers: int = 4,
        target_batch_rows: int = 1024,
        target_latency_ms: float | None = None,
        objective: str = "latency",
        vram_sampler: Callable[[], float | None] | None = None,
        min_batch_rows: int = 1,
        max_batch_rows: int = 65_536,
        max_batch_bytes: int | None = None,
        max_inflight: int | None = None,
        prefetch: int = 2,
        learned_hub: Any = None,
        learned_signature: str | None = None,
    ) -> None:
        if min_batch_rows < 1 or max_batch_rows < min_batch_rows:
            raise PlanError(
                f"InferencePool needs 1 <= min_batch_rows <= max_batch_rows, got "
                f"min_batch_rows={min_batch_rows}, max_batch_rows={max_batch_rows}"
            )
        if max_batch_bytes is not None and max_batch_bytes < 1:
            raise PlanError(f"InferencePool needs max_batch_bytes >= 1, got {max_batch_bytes}")
        self._factory = worker_factory
        self._num_workers = max(1, num_workers)
        # Bound the submitted-but-unyielded batches. Without a bound, `run` submits the
        # ENTIRE input before the first slow consumer pull returns (the non-blocking drain
        # only pops an already-done head), so every input batch and every result batch is
        # resident at once — an OOM proportional to the dataset, not to the pool. Four
        # batches per worker is Ray's guidance for keeping a pool fed: enough to hide the
        # dispatch/gather round-trip, small enough that memory scales with the pool.
        self._max_inflight = (
            max(1, max_inflight) if max_inflight is not None else self._num_workers * 4
        )
        self._prefetch = max(0, prefetch)
        self._min_rows = min_batch_rows
        self._max_rows = max_batch_rows
        # The smallest size an out-of-memory has proved too big, less a margin, held for the
        # rest of the run under every objective. A fixed size never lowered itself, so every
        # later batch failed and was bisected; the latency PID's next update put back a size
        # near the one that had just failed. Never below `min_batch_rows`, as under throughput.
        self._oom_ceiling: int | None = None
        target_rows = min(max(target_batch_rows, min_batch_rows), max_batch_rows)
        # Two adaptive objectives (see ml/autobatch). "latency" drives a PID toward
        # `target_latency_ms` (online serving); "throughput" hill-climbs batch size
        # toward max rows/sec under a VRAM cap (offline batch — the Ray Data bulk).
        self._latency_ctl = (
            _LatencyController(target_latency_ms, min_batch_rows, max_batch_rows, target_rows)
            if target_latency_ms is not None and objective == "latency"
            else None
        )
        self._throughput_ctl = None
        # Default the VRAM sampler so the throughput autobatcher's predictive cap is
        # actually fed live data (it is otherwise inert — no caller wires one). The
        # default returns None on a GPU-less host, so the guard stays a no-op there.
        if vram_sampler is None and objective == "throughput":
            from batcher.ml.gpu import sample_gpu_vram_fraction

            vram_sampler = sample_gpu_vram_fraction
        self._vram_sampler = vram_sampler
        if objective == "throughput":
            from batcher.ml.autobatch import ThroughputController

            # Thread the learned-stats hub + signature through so a recurring inference job
            # warm-starts the batch-size climb from its last plateau instead of paying the
            # full cold-start ramp every run. Both default to None → the pure hill-climb.
            self._throughput_ctl = ThroughputController(
                min_rows=min_batch_rows,
                max_rows=max_batch_rows,
                initial=target_rows,
                hub=learned_hub,
                signature=learned_signature,
            )
        elif objective != "latency":
            raise ValueError(f"objective must be 'latency' or 'throughput', got {objective!r}")
        # The controllers are read-modify-written from two threads now: `_credit` from
        # the consumer as it drains results, and `_note_oom` from whichever worker thread hit
        # the failure. Neither is a hot path — one call per batch — so a plain lock is the
        # right cost, and without it an OOM's ceiling could be overwritten by a concurrent
        # `update` that had already read the pre-failure size.
        self._ctl_lock = threading.Lock()
        # Built only now, from the controller's own starting size: built first, from the raw
        # `target_batch_rows`, the first batches ignored the bounds and any learned seed,
        # because a controller's size reaches the batcher only after a result comes back.
        ctl = self._latency_ctl or self._throughput_ctl
        self._batcher = _DynamicBatcher(
            ctl.current() if ctl is not None else target_rows,
            min_rows=min_batch_rows,
            max_bytes=max_batch_bytes,
        )

    def _note_oom(self, event: OomEvent) -> None:
        """Lower the batch-size target after a batch ran out of device memory.

        The retry recovers the *rows*; this is what stops the same failure recurring on the
        next batch. Both controllers need it and neither could infer it: the throughput
        controller is fed rows-per-second, and a batch that OOMs and is retried in halves
        produces a perfectly respectable one, so nothing in the measurement says a failure
        happened at all.

        Applied to the dispatch batcher too, so the *next* batch is actually built smaller
        rather than merely being re-split by the retry after failing again. The batcher is
        retargeted under the lock, so a consumer's update cannot land after it with a size
        read before the failure.
        """
        with self._ctl_lock:
            target = self._oom_target(event)
            if self._oom_ceiling is None or target < self._oom_ceiling:
                self._oom_ceiling = target
            self._batcher.set_target(self._bounded(target))

    def _oom_target(self, event: OomEvent) -> int:
        """The post-OOM batch-size ceiling, called with the controller lock held."""
        if self._throughput_ctl is not None:
            return self._throughput_ctl.note_oom(rows=event.failed, fit=event.fit)
        # Neither a fixed size nor the latency PID has a failure input, and giving the PID one
        # would hand it a second, incommensurable objective. The largest size the ladder ran is
        # the equivalent action, or half the failure when nothing ran, and `_bounded` holds
        # every later target under it: one batch that fits is no evidence that a size which
        # already failed has become safe.
        return max(self._min_rows, event.fit or event.failed // 2)

    def _bounded(self, target: int) -> int:
        """`target` inside the row bounds and under any out-of-memory ceiling."""
        high = self._max_rows if self._oom_ceiling is None else self._oom_ceiling
        return max(self._min_rows, min(target, high))

    def _credit(self, sent: _Sent, latency_ms: float) -> None:
        """Feed one completed batch to the active controller and move the batcher to its answer.

        Only a whole cut made under the version still held is a sample. One cut before the
        controller last moved measured a size it has left, and the stream's short remainder
        measured a size it never chose. Throughput is the rows *sent* over the time they took:
        a model that filters returns fewer, and counting those read it as slower than it ran.
        """
        with self._ctl_lock:
            if not sent.whole or sent.version != self._batcher.version:
                return
            target = self._observe(sent.rows, latency_ms)
            if target is not None:
                self._batcher.set_target(self._bounded(target))

    def _observe(self, rows: int, latency_ms: float) -> int | None:
        """`_credit`'s body, called with the controller lock already held."""
        if self._latency_ctl is not None:
            return self._latency_ctl.update(latency_ms)
        if self._throughput_ctl is not None:
            # A non-positive latency is a degenerate measurement (clock granularity,
            # an empty batch): skip it rather than feed an infinite throughput, which
            # would poison `best_throughput` so nothing ever "improves" again and the
            # controller freezes. Keep the current target until a real reading lands.
            if latency_ms <= 0:
                return self._throughput_ctl.current()
            throughput = rows / (latency_ms / 1000.0)
            vram = self._vram_sampler() if self._vram_sampler is not None else None
            return self._throughput_ctl.update(throughput, vram)
        return None

    def _publish_batch(
        self, rows: int, latency_ms: float, blocked_ms: float, pending: int, oom: OomEvent | None
    ) -> None:
        """Report one finished micro-batch and the pool's depth on the event bus.

        The pool already measures every one of these for its own controller and then threw
        them away, so a multi-hour batch-inference job — the workload with the longest gap
        between "started" and "finished" of anything the engine runs — reported no progress
        at all. `observe.InferenceProgress` and the `inference` metrics section were both
        written against these events and neither had a publisher.

        `blocked_ms` is the signal worth having: it is the time the *consumer* spent waiting
        on this pool, so a large value means the pool is the bottleneck and a near-zero one
        means the pool is starved by whatever feeds it. The two look identical in rows/sec
        and want opposite fixes — more workers, or a faster source.

        A no-op when nothing is listening, which is the default; this runs once per
        micro-batch, so it must cost a tuple check on the common path. A batch that ran out of
        memory and was split carries what its ladder learned as well.
        """
        from batcher._internal import events

        if not events.listening():
            return
        ladder = (
            {}
            if oom is None
            else {
                "oom_failed": oom.failed,
                "oom_fit": oom.fit,
                "oom_retry_ms": oom.retry_ms,
                "oom_reserved_bytes": oom.reserved_bytes,
                "oom_batch": oom.batch,
            }
        )
        events.publish(
            events.INFER,
            name="inference",
            rows=rows,
            latency_ms=latency_ms,
            blocked_ms=blocked_ms,
            **ladder,
        )
        events.publish(events.POOL, name="inference", size=self._num_workers, pending=pending)

    def run(self, batches: Iterable[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
        """Stream `batches` through the pool, yielding result batches in order.

        Examples:
            .. doctest::

                >>> pool = InferencePool(make_worker, num_workers=4)  # doctest: +SKIP
                >>> outputs = list(pool.run(ds.iter_batches()))  # doctest: +SKIP

        Args:
            batches: an iterable of `pyarrow.RecordBatch` to run through the workers.

        Returns:
            An iterator of the workers' output batches, in input order.
        """
        workers: Queue[Worker] = Queue()
        built: list[Worker] = []
        # A factory that raises partway through — the second of eight models finding the device
        # already full is the ordinary way this happens — must not leave the models it already
        # built resident. Each one can hold a CUDA context and a set of weights, so leaking them
        # turns a recoverable "size the pool smaller" into an OOM that outlives the failure and
        # takes the next attempt with it.
        try:
            for _ in range(self._num_workers):
                worker = self._factory()
                built.append(worker)
                workers.put(worker)
        except BaseException:
            _close_workers(built)
            raise

        def dispatch(batch: pa.RecordBatch, number: int) -> _Done:
            worker = workers.get()
            ladder: list[OomEvent] = []

            def note(event: OomEvent) -> None:
                ladder.append(event)
                self._note_oom(event)

            try:
                out, latency_ms = _run_with_oom_retry(worker, batch, note, batch_id=number)
            finally:
                workers.put(worker)
            return out, latency_ms, ladder[0] if ladder else None

        numbers = itertools.count()
        pending: deque[tuple[_Sent, Future[_Done]]] = deque()
        try:
            with ThreadPoolExecutor(max_workers=self._num_workers) as pool:

                def pop_head() -> pa.RecordBatch:
                    blocked = time.perf_counter()
                    sent, head = pending.popleft()
                    done = head.done()
                    out, latency_ms, oom = head.result()  # blocks until the head is done
                    # Time the *consumer* spent waiting on this pool, which is what
                    # distinguishes a saturated pool from a starved one — and is zero
                    # whenever the head had already finished before we asked.
                    blocked_ms = 0.0 if done else (time.perf_counter() - blocked) * 1000.0
                    self._publish_batch(out.num_rows, latency_ms, blocked_ms, len(pending), oom)
                    if oom is None:
                        # A split batch is credited to no controller. Its rows ran as pieces
                        # at sizes no controller chose, and its time includes the attempts
                        # that failed, so as one sample it would credit a size the device
                        # never ran. The ladder's event has already moved the target.
                        self._credit(sent, latency_ms)
                    return out

                def drain(block: bool) -> Iterator[pa.RecordBatch]:
                    while pending and (block or pending[0][1].done()):
                        yield pop_head()

                def make_room() -> Iterator[pa.RecordBatch]:
                    """Yield results until a slot is free for one more batch.

                    Blocking on the head here is what applies backpressure all the way to the
                    source iterator: `run` stops pulling input while the pool is saturated."""
                    while len(pending) >= self._max_inflight:
                        yield pop_head()

                def send(final: bool) -> Iterator[pa.RecordBatch]:
                    """Send the buffered rows while a whole batch is held, or any once `final`.

                    Each batch is cut only after a slot is free for it, so a size lowered while
                    this waited, by an out-of-memory in a running batch, applies to it."""
                    while self._batcher.ready(final):
                        yield from make_room()
                        cut = self._batcher.take(final)
                        if not cut.pieces:
                            return  # the target rose while this waited: read more input first
                        for piece in cut.pieces:
                            yield from make_room()
                            sent = _Sent(piece.num_rows, cut.version, cut.whole)
                            pending.append((sent, pool.submit(dispatch, piece, next(numbers))))
                        yield from drain(block=False)

                try:
                    for batch in _prefetched(batches, self._prefetch):
                        self._batcher.add(batch)
                        yield from send(final=False)
                    yield from send(final=True)
                    yield from drain(block=True)
                finally:
                    # A consumer that stops early — a `limit`, a `break`, an exception — leaves
                    # up to `max_inflight` batches submitted. The executor's shutdown waits for
                    # every one of them, so without this a query that read ten rows of a
                    # streamed inference still paid for the whole in-flight window of forward
                    # passes before returning. Cancelling only affects batches that have not
                    # started; the ones already on a device still finish, as they must.
                    for _sent, future in pending:
                        future.cancel()
        finally:
            _close_workers(built)


def _prefetched(batches: Iterable[pa.RecordBatch], depth: int) -> Iterator[pa.RecordBatch]:
    """`batches`, pulled `depth` ahead on a background thread.

    The pool's own measurement is what motivates this. `_publish_batch` reports `blocked_ms`
    precisely to separate a *saturated* pool from a *starved* one, and a starved pool is the
    common case for inference: the source is object storage plus a decode, the model is on a
    device, and until now one thread did both in turn. While a batch was being read the
    workers had nothing to do, and while the workers ran nothing was being read — so the two
    costs added instead of overlapping, however many workers the pool had.

    `depth` batches sit in a bounded queue, so peak memory grows by that many batches and no
    more; the source blocks once the queue is full, which is the same backpressure the rest of
    the engine applies. `depth=0` returns the iterable untouched, so the inline behaviour is
    still reachable and costs nothing.

    Three properties this has to get right, each of which is a way a prefetch thread goes
    wrong: an exception raised by the source must surface **to the consumer** rather than
    vanish on a daemon thread; a consumer that stops early (a `limit`, a `break`, an
    exception) must not leave the thread blocked on a full queue forever; and the thread must
    be joined before the generator returns so nothing outlives the pool.
    """
    if depth <= 0:
        yield from batches
        return
    queue: Queue = Queue(maxsize=depth)
    done = threading.Event()
    _END = object()

    def pump() -> None:
        try:
            for batch in batches:
                while not done.is_set():
                    try:
                        queue.put(batch, timeout=_POLL_S)
                        break
                    except Full:
                        continue  # the consumer is behind; check `done` and wait again
                else:
                    return  # the consumer abandoned the stream
            queue.put(_END)
        except BaseException as exc:  # re-raised on the consumer's thread, never swallowed
            # Handed over rather than logged: a source that fails must fail the query, and a
            # traceback printed on a worker thread is not a failure anyone sees.
            with contextlib.suppress(Exception):
                queue.put(exc)

    thread = threading.Thread(target=pump, name="batcher-inference-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            item = queue.get()
            if item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        done.set()
        # Drain one slot so a producer blocked on `put` can notice `done` and exit, then join
        # it: a thread still holding a reference to the source is a thread the caller's
        # `finally` cannot close over.
        with contextlib.suppress(Exception):
            queue.get_nowait()
        thread.join(timeout=_JOIN_S)


def _close_workers(workers: list[Worker]) -> None:
    """Call each worker's optional ``close()`` once the pool is done with it.

    `num_workers` models are the point of this pool, and each one can hold a CUDA context,
    an HTTP session, or a database handle. Without this they were released only whenever the
    garbage collector happened to reach them — so a script running two pools back to back
    could hold both generations of models in VRAM at once and OOM on the second. This mirrors
    `core.udf.lifecycle.teardown_udf`, including its best-effort contract: the results are
    already produced, so a failing `close` must not fail the run.

    Deduplicated by identity, because a factory is allowed to hand every slot the *same*
    object (`apply._apply_udf_autobatch` does exactly that to share one loaded model across
    the dispatch slots), and closing one model `num_workers` times is not a teardown.
    """
    seen: set[int] = set()
    for worker in workers:
        if id(worker) in seen:
            continue
        seen.add(id(worker))
        close = getattr(worker, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()
