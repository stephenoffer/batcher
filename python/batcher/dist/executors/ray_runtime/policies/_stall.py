"""What a map barrier does about tasks nobody is running: diagnose, relieve, or cancel them.

Split from the barrier's control loop, which decides *when* to ask; these answer what the
cluster looks like at that moment and act on it.
"""

from __future__ import annotations

from batcher._internal.logging import note_suppressed
from batcher.config import active_config

__all__: list[str] = []


def _stall_diagnosis(task_cpus: float, outstanding: int) -> str | None:
    """Why this barrier's outstanding tasks have not been placed, or `None`.

    The map path sizes each task's CPU share from its own partition, so the ask that is
    actually pending is `task_cpus` — not the ambient fleet envelope, which describes a
    whole worker. The rest of the envelope (GPUs, the memory grant, a custom accelerator)
    is still the fleet's, so it is folded in around that share.
    """
    try:
        from batcher.dist.executors.ray_runtime.capacity import Demand, describe_pending_demand
        from batcher.dist.executors.ray_runtime.scheduling import current_envelope

        demand = Demand.from_envelope(current_envelope(), count=outstanding)
        return describe_pending_demand(
            Demand(
                num_cpus=max(float(task_cpus), 1e-3),
                num_gpus=demand.num_gpus,
                memory_bytes=demand.memory_bytes,
                resources=demand.resources,
                count=outstanding,
            )
        )
    except Exception as exc:  # a diagnostic must never be the thing that fails the query
        from batcher._internal.logging import note_suppressed

        note_suppressed("dist", "diagnose the stalled barrier", exc)
        return None


def _unschedulable(diagnosis: str | None, waited: float) -> bool:
    """Whether a stall is one waiting cannot fix, and the autoscaler has had its turn.

    `describe_pending_demand` words its two unsatisfiable verdicts — no node advertises the
    resource, no node is wide enough for one task — as "no node ...", the prefix the actor-pool
    path (`map._room_for_actors`) already fails fast on. Without the same check here the
    barrier logged that exact verdict every two minutes, forever. Any other diagnosis (the
    cluster is merely full) can clear, so it is reported and waited on. An unsatisfiable one
    can still clear if the autoscaler adds a node of a new shape, so it is given
    `distributed.autoscale_wait_s` first; on a fixed cluster that is 0, and the first stall
    report is the last.
    """
    if not diagnosis or not diagnosis.startswith("no node"):
        return False
    return waited >= max(0.0, float(active_config().distributed.autoscale_wait_s))


def _cancel_inflight(ray, inflight: dict) -> None:
    """Cancel a failed stage's tasks, so they do not outlive the query that wanted them."""
    for ref in inflight:
        try:
            ray.cancel(ref)
        except Exception as exc:  # cancelling is cleanup; the ResourceError is the answer
            note_suppressed("dist", "cancel a failed stage's map task", exc)
            return


def _relieve_stall(task_cpus: float, *, pinned: bool) -> bool:
    """Hand the idle session fleet's cores back, so this stage's pending tasks can place.

    A warm fleet is a placement-group reservation of nearly the whole cluster, held for
    `distributed.session_fleet_idle_s` after the query that used it finished. That is what
    makes a *second* Batcher query cheap, and it is also what a stage of plain Ray tasks
    submitted outside the reservation waits on. Measured on a 27-node fleet: the uniform
    fan-out reserved 384 of 384 cores, so such a stage had no core to run on at all and
    waited out the idle timer.

    `yield_session_fleet` already knew how to resolve that and had one caller
    (`map._placeable_scheduling`), which covers the map and write stages and nothing else.
    Calling it here covers every stage that gathers through this barrier, and does so
    *reactively* — the fleet is kept warm right up to the point something else needs its
    cores, which is the whole value of keeping it.

    Args:
        task_cpus: What one pending task requests, the figure that has to become free.
        pinned: Whether this barrier's work runs on the fleet's own actors. Then the fleet
            must NOT be released: tearing it down would kill the actors mid-stage, turning a
            slow query into a failed one. `on_lost` is the caller's own marker for that —
            a stateless-task barrier passes none, an actor-pinned one must.

    Returns:
        Whether the fleet was released. `False` leaves the caller exactly where it was.
    """
    import logging

    from batcher._internal.logging import get_logger, log_kv, note_suppressed

    if pinned:
        return False
    try:
        from batcher.dist.fleet import yield_session_fleet

        if not yield_session_fleet(task_cpus):
            return False
    except Exception as exc:  # relief must never fail the stage
        note_suppressed("dist", "yield the idle fleet for a stalled stage", exc)
        return False
    log_kv(
        get_logger("dist"),
        logging.INFO,
        "released the idle shuffle fleet so this stage could be scheduled",
        task_cpus=task_cpus,
    )
    return True
