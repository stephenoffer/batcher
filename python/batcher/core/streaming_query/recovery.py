"""Where a streaming query goes back to after a fault, and when it may.

Apart from the engine's loop because it is a different question: the loop decides when the
next micro-batch runs, and this decides what a restart resumes from, which faults are worth
one, and when continuing would be a wrong answer rather than a recovery.

Layer: `core`. The checkpoint's own reading of its logs is `io`'s `recover`.
"""

from __future__ import annotations

import contextlib
from typing import Any

__all__ = ["can_restart", "max_consecutive_restarts", "recover_engine", "restartable_errors"]


def _unresolved(origin: dict[int, dict]) -> bool:
    """Whether `origin` is a broker's position from before it knew its starting offsets."""
    return origin.get(0) == {"offsets": {}}


def recover_engine(engine: Any) -> None:
    """Restore source position, batch counter, and running state from a checkpoint."""
    if engine._checkpoint is None:
        return
    from batcher.io.formats.streaming.checkpoint import recover

    plan = recover(engine._checkpoint)
    engine._batches = plan.start_batch
    engine._pending_finalize = plan.pending_finalize
    if plan.seek and 0 in plan.seek:
        engine._runner.seek(plan.seek[0])
    elif engine._origin is not None and not _unresolved(engine._origin):
        # Restarting in process with nothing committed. The source has moved, and without
        # this its first files were never offered again and the query ended without them.
        engine._runner.seek(engine._origin.get(0, {}))
    if 0 in plan.replay:
        engine._runner.replay(plan.replay[0])
    if plan.state is None:
        return
    # Continue the chain rather than restarting the count. A restart that reset this to
    # zero could write another full interval of deltas on top of the ones it just
    # replayed, so the chain recovery has to walk grows by an interval per restart — a
    # query restarted often enough would replay an unbounded one.
    engine._deltas_written = len(plan.state_deltas)
    if plan.state_deltas and getattr(engine._runner, "restore_state_chain", None) is None:
        # A multi-part *snapshot* (a spilled fold), not a changelog: the parts are halves
        # of one state and are combined, which `restore_state_parts` does.
        engine._runner.restore_state_parts([plan.state, *plan.state_deltas])
        return
    chain = getattr(engine._runner, "restore_state_chain", None)
    if plan.state_deltas and chain is not None:
        # A base plus the changelog after it. Combining is the aggregate algebra, so the
        # runner does it — this layer only knows the checkpoint held a sequence.
        chain([plan.state, *plan.state_deltas])
        return
    restore = getattr(engine._runner, "restore_state", None)
    if restore is not None:
        restore(plan.state)


def can_restart(engine: Any) -> bool:
    """Whether the source and state can go back to the last commit without a new process.

    A committed epoch recorded both. Before the first commit there is nothing to restore a
    fold from, so once an epoch has reached one, replaying it would count its rows twice.
    A broker that had not resolved its starting offsets cannot be returned to them either
    once it has delivered rows: "latest" now names a later offset than it did. Both used to
    carry on and report success over a wrong answer; surfacing the fault lets the next run
    start clean.
    """
    store = engine._checkpoint
    committed = store.commits.last_committed()
    if committed is not None:
        return bool(store.offsets.position_at(committed)) or engine._origin is None
    stateful = getattr(engine._runner, "has_state", None)
    if engine._publishing and stateful is not None and stateful():
        return False
    return not (_unresolved(engine._origin or {}) and engine._runner.positions() != engine._origin)


def max_consecutive_restarts() -> int:
    """How many *consecutive* (no-progress) restarts before a stream surfaces the
    fault — the profile-aware recompute budget (higher under `resilience="spot"`)."""
    from batcher.config import active_config

    return active_config().distributed.recovery_max_attempts


def restartable_errors() -> tuple[type[BaseException], ...]:
    """Transient fault types worth a checkpoint restart (a lost worker / dropped
    connection), not a logic error. Built lazily so `ray` stays optional.

    `RayTaskError` itself is deliberately absent: it carries whatever a task raised, so a
    restart on it re-runs a deterministic bug, and every side effect of the epoch, up to
    `recovery_max_attempts` times before the same error surfaces. Ray fuses the task's
    own exception type into the class it raises, so a task that lost data is still caught
    here as the `ResourceError` or `RetryableShuffleError` it raised -- the same rule
    `dist`'s `is_recoverable_task_failure` applies, which `core` cannot import.
    """
    from batcher._internal.errors import ResourceError, RetryableShuffleError

    errs: tuple[type[BaseException], ...] = (ResourceError, RetryableShuffleError)
    with contextlib.suppress(Exception):
        import ray

        errs = (*errs, ray.exceptions.RayActorError)
    return errs
