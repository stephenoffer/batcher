"""A measured profile's operators as bus events, one start and one end each."""

from __future__ import annotations

import re
from typing import Any

__all__ = ["metric_kind", "publish_stages"]


def publish_stages(profile: object, query_id: str) -> None:
    """Replay the measured profile onto the bus as per-operator start/end pairs.

    The engine measures operators in Rust and hands the whole profile back at once, so the
    per-stage events are emitted here, after the fact, rather than live. That is an honest
    limit of where the measurement happens: the dashboard's timeline is exact, and it fills
    in when the query completes rather than growing during it.

    A distributed run's *worker* sub-plan is replayed too, tagged ``scope="worker"``. Its
    operators live in a separate op-id space from the driver tree, so a sink that keys on
    `op_id` must filter on the scope rather than assume the ids are unique — `observe.store`
    does. Without them a distributed query reported no scan at all, because on that path the
    scan happens on the workers and only the combine survives on the driver.
    """
    from batcher._internal import events

    if not events.listening():
        return
    for op in getattr(profile, "ops", ()):
        events.publish(
            events.STAGE_START,
            query_id=query_id,
            # Normalized here as well as on the end event, so the pair naming one `op_id`
            # cannot disagree about what that operator is called — and so a dashboard shows
            # `map_batches` beside `scan` and `hash_join` rather than one node in a
            # different case from all its neighbours.
            name=metric_kind(op.kind),
            op_id=op.op_id,
            est_rows=None if op.est_rows != op.est_rows else op.est_rows,  # NaN → None
        )
        events.publish(events.STAGE_END, query_id=query_id, **_stage_fields(op, "driver"))
    for op in getattr(profile, "worker_ops", ()):
        events.publish(events.STAGE_END, query_id=query_id, **_stage_fields(op, "worker"))
    for decision in getattr(profile, "decisions", ()):
        events.publish(events.DECISION, query_id=query_id, **decision.to_dict())


_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def metric_kind(kind: str) -> str:
    """One operator vocabulary for the counters, whichever tree the profile came from.

    The engine names operators by their IR tag — `scan`, `hash_join`. A UDF pipeline has no
    IR, so its profile is built off the *logical* tree and names each node by its class:
    `Scan`, `MapBatches`. Both are correct where they are rendered, and folding them into
    one counter map without reconciling them gives `scan` and `Scan` as separate series for
    the same operator — which also made "rows read from sources" miss every ML pipeline,
    because the scan it was looking for was spelled the other way.

    Snake-casing the class name lands exactly on the IR tag for every relational node and
    leaves an already-tagged name untouched, so this is a normalization rather than a second
    vocabulary. It keeps the one distinction the logical tree adds and the IR cannot:
    `MapRows` and `MapBatches` are the same node and 10-100x apart in cost, so they stay
    apart as `map_rows` and `map_batches`.

    Args:
        kind: The operator name off an `OpProfile`.

    Returns:
        The snake_case name to report it under.
    """
    return _CAMEL_BOUNDARY.sub("_", kind).lower()


def _stage_fields(op: Any, scope: str) -> dict[str, Any]:
    """The whole measured record for one operator, as `STAGE_END` fields.

    The engine measures far more than time and output rows — CPU across every worker thread,
    the bytes routed to spill, real block-device I/O, page faults, which tier ran the per-row
    work — and this event was carrying three of those fields. Everything the profile holds
    goes on the bus, because the process-wide export cannot report a figure that never
    reached it, and `plan.profile` is where the transcription already happened.
    """
    return {
        "name": metric_kind(op.kind),
        "op_id": op.op_id,
        "scope": scope,
        # False on a path the engine did not measure — an out-of-core run, or a plan the
        # metadata fast path answered. The timeline still wants the stage; a counter must not
        # fold it in, or every such query would add operators with zero rows and zero time
        # and deflate the per-kind averages a capacity dashboard reads.
        "measured": op.measured,
        "rows_in": op.rows_in,
        "rows_out": op.rows_out,
        "elapsed_ms": op.elapsed_ms,
        "cpu_ms": op.cpu_ms,
        "threads": op.threads,
        "result_bytes": op.result_bytes,
        "peak_rss_bytes": op.peak_rss_bytes,
        "spilled": op.spilled,
        "spill_bytes": op.spill_bytes,
        "backend": op.backend,
        "minor_faults": op.minor_faults,
        "major_faults": op.major_faults,
        "vol_ctx_switches": op.vol_ctx_switches,
        "invol_ctx_switches": op.invol_ctx_switches,
        "io_read_bytes": op.io_read_bytes,
        "io_write_bytes": op.io_write_bytes,
    }
