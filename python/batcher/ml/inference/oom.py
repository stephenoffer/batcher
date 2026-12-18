"""Surviving a device out-of-memory by shrinking the batch, and reporting what that proved.

`InferencePool` runs every batch through `_run_with_oom_retry`. A batch that runs out of
device memory is released and retried in halves until the pieces fit, and the descent ends in
one `OomEvent`: the smallest size that failed, the largest that then ran, how long it all
took, and what the device held when it first refused. The pool's batch-size controllers
steer by that event, so it is the whole of what they learn from a failure.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from batcher._internal.logging import note_suppressed

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["OomEvent"]


@dataclass(frozen=True)
class OomEvent:
    """What one out-of-memory ladder established about the batch sizes the device takes.

    Attributes:
        rows: The size of the batch the ladder started from.
        failed: The smallest size that ran out of memory: the tightest upper bound proved.
        fit: The largest size that then ran, smaller than `failed`, or None if none did.
        retry_ms: Wall time of the whole ladder, the failed attempts included.
        reserved_bytes: What this process's allocator held on the device when it first
            refused, read before the cache was released. None where torch gives no reading.
            It is not a peak over the ladder: torch's peak counter is process-wide, and
            resetting it per ladder would race every other worker on the device.
        batch: The caller's number for the batch, or None when the caller numbers none.
    """

    rows: int
    failed: int
    fit: int | None
    retry_ms: float
    reserved_bytes: int | None
    batch: int | None


@dataclass
class _Ladder:
    """One descent's state, shared by every level of the recursion."""

    rows: int
    batch: int | None
    start: float = field(default_factory=time.perf_counter)
    failed: list[int] = field(default_factory=list)
    ran: list[int] = field(default_factory=list)
    reserved_bytes: int | None = None

    def event(self) -> OomEvent:
        tightest = min(self.failed)
        below = [rows for rows in self.ran if rows < tightest]
        return OomEvent(
            rows=self.rows,
            failed=tightest,
            fit=max(below) if below else None,
            retry_ms=(time.perf_counter() - self.start) * 1000.0,
            reserved_bytes=self.reserved_bytes,
            batch=self.batch,
        )


def _is_cuda_oom(exc: BaseException) -> bool:
    """Whether `exc` is an accelerator out-of-memory error.

    Delegates to the one classifier in `_internal.hardware.devices`, because the same question
    is asked by the distributed fault policy and by the OOM ladder, and three copies of a
    substring list is how one of them silently stops recognizing a vendor the others handle
    (this copy did not know HIP's phrasing, so the halving retry was inert on every ROCm host).
    """
    from batcher._internal.hardware.devices import is_device_oom

    return is_device_oom(exc)


def _empty_cuda_cache() -> None:
    """Best-effort release of cached accelerator blocks so a halved retry has room to run.

    Delegates to `release_device_cache`, which collects Python garbage *before* emptying the
    cache. That ordering is what the local version was missing: on this path the failing
    batch's tensors are still referenced by the exception's traceback frames, so the allocator
    cannot return their blocks and the retry re-ran with much of the memory that just
    overflowed."""
    from batcher._internal.hardware.devices import release_device_cache

    with contextlib.suppress(Exception):
        release_device_cache()


def _reserved_bytes() -> int | None:
    """What the allocator holds on the calling thread's device; None when it cannot be read."""
    from batcher._internal.hardware.devices import device_memory_reserved_bytes

    try:
        return device_memory_reserved_bytes()
    except Exception as exc:  # a reading must never fail the batch the ladder is saving
        note_suppressed("ml", "read device memory at an out-of-memory", exc)
        return None


def _run_with_oom_retry(
    worker: Callable[[pa.RecordBatch], pa.RecordBatch],
    batch: pa.RecordBatch,
    on_oom: Callable[[OomEvent], None] | None = None,
    *,
    batch_id: int | None = None,
    _ladder: _Ladder | None = None,
) -> tuple[pa.RecordBatch, float]:
    """Run `worker(batch)`, surviving a device OOM by releasing memory and shrinking.

    A transient VRAM spike (a fragmented allocator, a co-tenant model) can OOM a batch that
    would fit at half the size. Rather than fail the job, free the cache and run the two halves
    independently, concatenating their per-row-independent inference outputs — equivalent to
    the whole batch. Re-raises once a single row still OOMs (a genuine over-allocation, not a
    too-large batch) or for any non-OOM error.

    Two refinements over halving unconditionally, both from `classify_oom`:

    * A **fragmented** allocator is retried once at the *same* size after its cached blocks are
      released. The memory was there all along in pieces too small to serve the request, so
      halving throws away half the throughput to work around a problem that releasing the
      cache just solved. If it fails again the size really is the issue and the split proceeds.
    * An **occupied** device — one whose memory a co-tenant holds — is not split at all. This
      process's batch is not what filled the device, so halving it sixteen times recovers
      nothing and turns one placement mistake into minutes of wasted GPU time. The error is
      re-raised with what was measured, which is what a scheduler needs to act on.

    Args:
        worker: The per-batch transform to run.
        batch: The batch to run it on.
        on_oom: Called with the ladder's `OomEvent` once it ends, before the result returns or
            the error propagates. This is how the batch-size controller learns of a failure it
            could not predict; without it the halved batch succeeds, reports good throughput,
            and the climb grows straight back into the same OOM.
        batch_id: The caller's number for `batch`, carried into the event.
        _ladder: The descent this call is a level of. Internal: the top-level call creates it
            and the halves share it, which is what makes the whole ladder one reported event.

    Returns:
        `(output_batch, latency_ms)`. The latency is the wall time of the whole call, so after
        a split it includes the attempts that failed.

    **One event, one report, of the smallest size that failed and the largest that ran.** The
    controller counts *consecutive* out-of-memory failures and backs off harder on each,
    reasoning that a repeat means the estimate of how much too big the batch was is itself
    wrong. The levels of one bisection are not repeats — they are one failure being narrowed —
    so reporting each of them inflated the streak by the depth of the ladder and compounded the
    backoff by it. Measured against a model that accepts 16 rows: a single 256-row batch drove
    the ceiling to **1 row**, and every later batch in the run was dispatched one row at a
    time. Nothing failed, nothing warned, and the job ran at a sixteenth of the throughput the
    device was capable of.

    Reporting the *outermost* size instead is correct but nearly useless. A bisection ends
    knowing that 32 failed and 16 fit — a bracket around the true limit — and saying only "256
    failed" throws that away, leaving the ceiling to crawl down at the backoff ratio over eight
    more failed batches.

    The smallest failure alone was not enough either. Against a model that accepts four rows,
    a ladder of 16, 8, 4, 4, 8, 4, 4 reported only that 8 failed, and backing off from 8
    landed on 6, which failed again. The ladder had *run* four, so the event carries that too,
    and a controller that settles there repeats no failure while the limit holds.
    """
    top = _ladder is None
    ladder = _Ladder(rows=batch.num_rows, batch=batch_id) if _ladder is None else _ladder
    start = time.perf_counter()
    try:
        out = worker(batch)
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        from batcher._internal.hardware.devices import classify_oom

        verdict = classify_oom(exc)
        if not verdict.should_shrink:
            raise
        if not ladder.failed:
            ladder.reserved_bytes = _reserved_bytes()  # before the release frees it
        ladder.failed.append(batch.num_rows)
        _empty_cuda_cache()
        try:
            out = _retry(worker, batch, on_oom, ladder, exc, verdict.should_retry_same_size)
        finally:
            # After the descent, so the event holds the whole bracket rather than only the
            # size this level started with. In a `finally` because a ladder that ends in a
            # genuine over-allocation still established a bound worth keeping.
            if top:
                _report_oom(on_oom, ladder)
    else:
        ladder.ran.append(batch.num_rows)
    return out, (time.perf_counter() - start) * 1000.0


def _retry(
    worker: Callable[[pa.RecordBatch], pa.RecordBatch],
    batch: pa.RecordBatch,
    on_oom: Callable[[OomEvent], None] | None,
    ladder: _Ladder,
    exc: Exception,
    same_size: bool,
) -> pa.RecordBatch:
    """The ladder's next step after `batch` raised `exc`: the same size once, or halves."""
    if same_size:
        try:
            return worker(batch)
        except Exception as retry_exc:
            if not _is_cuda_oom(retry_exc):
                raise
    if batch.num_rows <= 1:
        raise exc
    mid = batch.num_rows // 2
    left, _ = _run_with_oom_retry(worker, batch.slice(0, mid), on_oom, _ladder=ladder)
    right, _ = _run_with_oom_retry(worker, batch.slice(mid), on_oom, _ladder=ladder)
    from batcher.plan.types import one_batch

    # Concatenate the halves into a single batch. `one_batch` is the shared compaction: it
    # keeps every row and raises a clear error on a genuine offset overflow rather than
    # returning a prefix, which a large binary, string or list inference output can reach.
    return one_batch([left, right])


def _report_oom(on_oom: Callable[[OomEvent], None] | None, ladder: _Ladder) -> None:
    """Tell the batch-size controller what this ladder proved, once, when it ends.

    Never from inside the recursion. Best-effort: telemetry must not fail a batch the ladder
    already recovered.
    """
    if on_oom is None or not ladder.failed:
        return
    with contextlib.suppress(Exception):
        on_oom(ladder.event())
