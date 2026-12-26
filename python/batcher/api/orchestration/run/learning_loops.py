"""Close the learning loops: what a completed run measured flows back to the learners.

The last step of the contract loop. Core measured the run; these record it so Kyber and
Carbonite plan the next run from it. Every write here only steers a later performance
choice, so recording is result-invariant, and none of it may fail a query.
"""

from __future__ import annotations

import time

from batcher._internal.logging import note_suppressed


def _close_learning_loops(
    plan, logical_opt, ctx, rm, sources, resolved, table, decisions, *, started: float
):
    """Feed this run's measured outcome back to the learners.

    Output size, per-column distinct counts and quantiles, the filter's measured
    selectivity, the conductor's tuning loops, and the memory-pressure flap rate. Every one
    of these only steers a later *performance* choice, so recording is result-invariant.

    Only `learn_column_stats` needs the *resident* input batches, which is why the
    out-of-core paths call `_close_resident_free_loops` instead of this — they never
    materialize the input, but everything else they measured is just as real.
    """
    from batcher.api.terminal._metadata import learn_column_stats

    learn_column_stats(
        ctx.hub, resolved.batches, sources, plan, resolved.complete, resolved.selected
    )
    _close_resident_free_loops(
        plan, logical_opt, ctx, rm, sources, table.num_rows, decisions, started=started
    )


def record_cardinality_outcome(hub, plan, sources, out_rows: int) -> None:
    """Record the two loops every completed run can close, whatever route it took.

    The measured output count (which corrects this plan signature's cardinality next run)
    and the filter's measured selectivity ratio. Neither needs the input resident, a
    resource manager, or the optimizer's per-join decisions — only the plan, its sources and
    how many rows came out — which is what lets the in-memory, out-of-core and explicit
    ``spill=True`` routes all close them from the one definition instead of each recording
    a different subset (the explicit spill route recorded nothing at all).

    Args:
        hub: The metadata hub to record into; a `None` hub is a no-op.
        plan: The pre-optimization plan — the identity the learner keys on.
        sources: The plan's bound sources, for the selectivity denominator.
        out_rows: Rows the run actually produced.
    """
    from batcher import kyber

    kyber.record_execution(hub, plan, out_rows)
    kyber.record_selectivity(hub, plan, sources, out_rows)


def close_plan_learning_loops(
    plan, logical_opt, ctx, sources, out_rows: int, decisions, *, started: float
) -> None:
    """The learning loops that read only the *plan and its data* — no resource manager.

    Measured output cardinality, the filter's measured selectivity, and the conductor's
    per-run tuning feedback. Split out from `_close_resident_free_loops` so a path that
    makes **no resource decision** can still close them: `fast_path` skips Carbonite
    admission and sizing by construction, so it has no `rm` to report a flap rate from and
    no envelope high-water mark to publish — but everything here it measured just as truly
    as the ordinary path did, and dropping it was what made "no cross-query learning" the
    price of skipping the orchestration. The two are independent, and this is the seam.

    Args:
        plan: The pre-optimization plan — the identity the learners key on.
        logical_opt: The optimized logical plan the run executed.
        ctx: The execution context carrying the hub to record into.
        sources: The plan's bound sources, for the selectivity denominator.
        out_rows: Rows the run actually produced.
        decisions: The optimizer's per-join build-side decisions.
        started: `time.perf_counter()` at the start of the run, for the wall time.
    """
    from batcher.api.tuning import record_run_feedback, total_source_rows

    record_cardinality_outcome(ctx.hub, plan, sources, out_rows)
    record_run_feedback(
        ctx.hub,
        plan,
        logical_opt,
        decisions,
        out_rows=out_rows,
        input_rows=total_source_rows(sources),
        wall_ms=(time.perf_counter() - started) * 1000.0,
    )


def _close_resident_free_loops(
    plan, logical_opt, ctx, rm, sources, out_rows: int, decisions, *, started: float
):
    """The learning loops that need no resident input batches.

    Split out because the spill paths used to record the output row count and nothing else,
    which left the optimizer learning least from exactly the queries that most needed it:
    a query big enough to go out-of-core taught it no filter selectivity, no shuffle volume,
    no group-reduction ratio, no join outcome, and no memory-pressure flap rate. That is
    self-reinforcing — those are the very inputs whose absence keeps the next run's estimate
    poor enough to spill again.

    None of these reads a batch. `record_selectivity` divides the output count by the
    source's footer row count, `record_run_feedback` takes counts and a wall time, and the
    flap rate comes off the resource manager — all available whether the input was resident
    or streamed from disk. (`learn_column_stats` genuinely cannot run here: it measures
    ndv/quantiles from the scanned batches, and an out-of-core run never holds them.)

    The flap rate is the sharpest of them: it exists to stiffen de-escalation for a workload
    that oscillates under memory pressure, and it was being recorded only on the path that
    did *not* hit pressure.
    """
    close_plan_learning_loops(plan, logical_opt, ctx, sources, out_rows, decisions, started=started)
    _record_flap_rate(ctx.hub, rm)
    # The envelope's high-water mark, the spill volume and the cache's hit rate, onto the
    # bus — read here for the same reason the flap rate is, and only here: at admission none
    # of it has happened yet. Self-gating on whether anything is listening, so a process
    # exporting no metrics does not pay for a reading nothing reads.
    _publish_resource_gauges(rm)


def _publish_resource_gauges(rm: object) -> None:
    """Publish Carbonite's reading to the event bus. Best-effort; never breaks a query."""
    try:
        rm.publish_stats()  # type: ignore[attr-defined]
    except Exception as exc:  # telemetry must never fail a run
        note_suppressed("api", "publish Carbonite resource gauges", exc)


def _record_flap_rate(hub: object, rm: object) -> None:
    """Persist this run's measured pressure-flap rate. Best-effort; never breaks a query.

    The manager reads a past run's flap rate at construction to stiffen de-escalation for an
    oscillating workload, so without this write that read stays permanently cold.
    """
    try:
        from batcher.carbonite.memory.pressure import record_flap_rate

        rate = rm.flap_rate()  # type: ignore[attr-defined]
        if rate is not None:
            record_flap_rate(hub, rate)  # type: ignore[arg-type]
    except Exception as exc:  # a learned write must never fail a run
        # Noted, not swallowed, and this is the write where the distinction matters most.
        # It is the producer half of a loop that has already been permanently inert once
        # (`PressureMonitor.flap_rate` records why), and a silent failure here reproduces
        # that exactly: the reader keeps finding a cold store, the hysteresis keeps its
        # static weight, and nothing anywhere says the write never happened.
        note_suppressed("api", "record the measured pressure-flap rate", exc)
