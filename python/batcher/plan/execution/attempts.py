"""Which way a stage actually ran, recorded as numbered attempts of one execution.

A plan says how a stage *should* run, and what runs can differ. A broadcast join whose build
side outgrows its budget is abandoned for a co-partition shuffle: the broadcast's work is
lost, the shuffle answers, and until this record neither the decline nor what it cost was
written anywhere. Every measurement the query left behind was filed under a plan that asked
for a broadcast, and nothing said a broadcast had been tried.

So a stage that can be tried more than one way runs each try as an attempt of one
`AttemptSeries`. Every attempt that ends is published once, as a `Decision`, carrying the
chain of choices behind it -- what the user requested, what the plan chose, what the
resource manager granted, what was dispatched and what completed -- with its outcome and its
own elapsed time. A declined attempt is therefore costed separately from the one that won.

Identity has four parts:

* the **query**, as `reported_query_id` gives it: the event log's id when one was minted, so
  these records join the rest of that query's events, else the id the runtime minted for it;
* the **stage**, a digest of what the stage computes (`stage_id_of`), so the same join in the
  next run of the same query carries the same id;
* the **attempt**, numbered within its series and given a random id of its own, which is what
  a feedback row recorded while it ran carries (`current_attempt_id`);
* the **placement epoch**, how many times this query has moved work to a different worker,
  so an attempt that completed after a recovery is distinguishable from one that did not.

Neutral (layer 1): every subsystem and `dist` may record through it.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import json
import time
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from batcher._internal import events
from batcher._internal.logging import note_suppressed
from batcher.plan.profile import Decision

if TYPE_CHECKING:
    from batcher.plan.logical import Join

__all__ = [
    "DECLINED",
    "FAILED",
    "WON",
    "AttemptSeries",
    "ExecutionAttempt",
    "advance_placement_epoch",
    "current_attempt_id",
    "execution_scope",
    "join_attempts",
    "reported_query_id",
    "stage_id_of",
]

#: The attempt produced the stage's result.
WON = "won"
#: The attempt gave the stage up by its own measured check, and another way ran instead.
DECLINED = "declined"
#: The attempt raised.
FAILED = "failed"


@dataclasses.dataclass(slots=True)
class _Execution:
    """What every attempt of one query reads: the id it reports under and its placement."""

    query_id: str
    placement_epoch: int = 0


_EXECUTION: contextvars.ContextVar[_Execution | None] = contextvars.ContextVar(
    "batcher_execution", default=None
)
_ATTEMPT: contextvars.ContextVar[str] = contextvars.ContextVar("batcher_attempt", default="")


@contextlib.contextmanager
def execution_scope(query_id: str) -> Iterator[str]:
    """Make one id the identity every attempt and feedback row in the block reports under.

    The event log's id wins when one is ambient, since that is the id every other event of
    the query already carries; `query_id` is the fallback for a query nothing is listening
    to. Re-entrant: a scope opened inside an active one keeps it, because a terminal op is
    one execution however many relational runs it makes.

    Args:
        query_id: The id to report under when no event-log id is ambient.

    Yields:
        The id in force.
    """
    active = _EXECUTION.get()
    if active is not None:
        yield active.query_id
        return
    execution = _Execution(events.current_query_id() or query_id)
    token = _EXECUTION.set(execution)
    try:
        yield execution.query_id
    finally:
        _EXECUTION.reset(token)


def reported_query_id() -> str:
    """The id this execution's records report under, or the ambient event id outside one.

    Returns:
        The execution's id, the event log's ambient id, or `""`.
    """
    active = _EXECUTION.get()
    return active.query_id if active is not None else events.current_query_id()


def advance_placement_epoch() -> None:
    """Record that this query just moved work to a different worker.

    Every attempt that ends afterwards reports the new epoch. Outside an execution there is
    nothing to advance, and the call does nothing.
    """
    active = _EXECUTION.get()
    if active is not None:
        active.placement_epoch += 1


def current_attempt_id() -> str:
    """The id of the attempt running on this context, or `""` when none is.

    Returns:
        The running attempt's id.
    """
    return _ATTEMPT.get()


def stage_id_of(kind: str, ir: dict[str, Any]) -> str:
    """A stage id that names what the stage computes, stable across runs of the same plan.

    Args:
        kind: The stage's operator, which prefixes the id so a reader can tell stages apart.
        ir: The stage's IR, inputs included. An input is named by its source id and key, not
            its rows, so the two joins of one query get different ids while the same join in
            the next run of the query keeps its id.

    Returns:
        ``<kind>-<12 hex digits>``.
    """
    # A cache key, not a security claim: `usedforsecurity=False` keeps it working on a FIPS
    # host, where a bare `sha1()` raises (see `test_internal_digests_are_fips_safe`).
    text = json.dumps(ir, sort_keys=True, default=str).encode()
    return f"{kind}-{hashlib.sha1(text, usedforsecurity=False).hexdigest()[:12]}"


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionAttempt:
    """One way a stage was tried, the choices behind it, and what came of it."""

    query_id: str
    stage_id: str
    #: 1-based position within the stage's series.
    attempt: int
    attempt_id: str
    placement_epoch: int
    #: What was being chosen, such as ``join_strategy``.
    choice: str
    #: What the user pinned, `""` when nothing was.
    requested: str
    #: What the plan chose.
    planned: str
    #: What the resource manager allowed, `""` when it was not asked.
    granted: str
    #: What this attempt started.
    dispatched: str
    #: What finished: `dispatched` when the attempt won, `""` otherwise.
    completed: str
    #: `WON`, `DECLINED` or `FAILED`.
    outcome: str
    elapsed_ms: float
    reason: str = ""

    def to_decision(self) -> Decision:
        """The attempt as the `Decision` the event log and dashboard already record.

        Returns:
            An ``attempt`` decision whose detail is every field of this record.
        """
        summary = (
            f"{self.choice} attempt {self.attempt} of {self.stage_id}: {self.dispatched} "
            f"{self.outcome} after {self.elapsed_ms:.1f} ms"
        )
        if self.reason:
            summary += f" ({self.reason})"
        return Decision(
            subsystem="core",
            category="attempt",
            summary=summary,
            detail=dataclasses.asdict(self),
        )


class _Running:
    """The handle an attempt's body uses to give the stage up without raising."""

    __slots__ = ("declined",)

    def __init__(self) -> None:
        self.declined: str | None = None

    def decline(self, reason: str) -> None:
        """End this attempt as `DECLINED`, so the series can try another way."""
        self.declined = reason


class AttemptSeries:
    """The numbered attempts of one stage, each published once when it ends.

    Args:
        stage_id: The stage's id, from `stage_id_of`.
        choice: What the attempts choose between, such as ``join_strategy``.
        planned: What the plan chose.
        requested: What the user pinned, if anything.
        granted: What the resource manager allowed, if it was asked.
    """

    def __init__(
        self, stage_id: str, choice: str, *, planned: str, requested: str = "", granted: str = ""
    ) -> None:
        self.stage_id = stage_id
        self.choice = choice
        self.planned = planned
        self.requested = requested
        self.granted = granted
        self.attempts: list[ExecutionAttempt] = []

    @contextlib.contextmanager
    def attempt(self, dispatched: str) -> Iterator[_Running]:
        """Run one attempt of the stage; it ends when the block does.

        It ends `WON` when the block completes, `DECLINED` when the block called `decline`,
        and `FAILED` when the block raised, in which case the exception propagates unchanged.
        Feedback recorded inside the block carries this attempt's id.

        Args:
            dispatched: The way this attempt runs the stage.

        Yields:
            The handle whose `decline` gives the stage up.
        """
        running = _Running()
        attempt_id = uuid.uuid4().hex[:16]
        token = _ATTEMPT.set(attempt_id)
        started = time.perf_counter()
        outcome = FAILED
        try:
            yield running
            outcome = WON if running.declined is None else DECLINED
        finally:
            _ATTEMPT.reset(token)
            self._record(
                attempt_id,
                dispatched,
                outcome,
                (time.perf_counter() - started) * 1000.0,
                running.declined or "",
            )

    def _record(
        self, attempt_id: str, dispatched: str, outcome: str, elapsed_ms: float, reason: str
    ) -> None:
        """Append the ended attempt and publish it; observation never fails the query."""
        active = _EXECUTION.get()
        record = ExecutionAttempt(
            query_id=reported_query_id(),
            stage_id=self.stage_id,
            attempt=len(self.attempts) + 1,
            attempt_id=attempt_id,
            placement_epoch=active.placement_epoch if active is not None else 0,
            choice=self.choice,
            requested=self.requested,
            planned=self.planned,
            granted=self.granted,
            dispatched=dispatched,
            completed=dispatched if outcome == WON else "",
            outcome=outcome,
            elapsed_ms=elapsed_ms,
            reason=reason,
        )
        self.attempts.append(record)
        try:
            events.publish(events.DECISION, **record.to_decision().to_dict())
        except Exception as exc:  # a broken sink must not fail the stage it observed
            note_suppressed("plan", "publish an execution attempt", exc)


def join_attempts(join: Join) -> AttemptSeries:
    """The series a distributed join records its strategies in.

    Named in the plan's own vocabulary: `planned` is `Join.strategy`, and an attempt's
    `dispatched` is the strategy it ran (``hash`` is the co-partition shuffle), so a record
    compares what the plan chose with what completed without a translation between them.

    Args:
        join: The join about to run.

    Returns:
        An empty series for this join's stage.
    """
    return AttemptSeries(stage_id_of("join", join.to_ir()), "join_strategy", planned=join.strategy)
