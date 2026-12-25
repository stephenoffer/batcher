"""Whether a cached shuffle fleet can still be used: its Ray session, and its actors.

Asked by `_fleet` before the warm session fleet is handed to another query, and before one
that lost an actor is torn down. Layer: `dist` (scheduling).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from batcher.dist.fleet._fleet import ShuffleFleet

__all__: list[str] = []


def _from_this_session(fleet: ShuffleFleet) -> bool:
    """Whether `fleet` was spawned in the Ray session this driver is attached to now.

    `False` only on positive evidence of a different session. A fleet whose session could
    not be read at spawn keeps the behaviour it had before the stamp existed, and the
    liveness ping in `_acquire_session_fleet` still guards it.
    """
    stamp = getattr(fleet, "session", None)  # a handle-shaped stand-in carries no stamp
    if stamp is None:
        return True
    from batcher.dist.executors.ray_runtime.scheduling import ray_session_key

    return stamp == ray_session_key()


#: Seconds a worker has to answer a question that costs it nothing (its address, its node, a
#: new grant). These run on the actor's control threads, so a worker that is merely busy still
#: answers. One whose machine stopped responding does not, and without a limit the query waited
#: until Ray noticed the machine was gone.
PROBE_TIMEOUT_S = 10.0


def _session_fleet_alive(fleet: ShuffleFleet) -> bool:
    """Whether every actor in `fleet` is still reachable (cheap liveness ping)."""
    import ray

    if not fleet.actors:
        return False
    try:
        ray.get([a.addr.remote() for a in fleet.actors], timeout=PROBE_TIMEOUT_S)
        return True
    except Exception:
        return False


def _any_actor_alive(fleet: ShuffleFleet) -> bool:
    """Whether at least one actor in `fleet` answers, so there is something to preserve."""
    import ray

    refs = [a.addr.remote() for a in fleet.actors]
    done, _ = ray.wait(refs, num_returns=len(refs), timeout=PROBE_TIMEOUT_S) if refs else ([], [])
    for ref in done:
        with contextlib.suppress(Exception):
            ray.get(ref)
            return True
    return False


#: How much thinner than the current sizing a cached fleet may be before it is respawned.
#:
#: A cached fleet is normally kept: respawning costs 1-2s and the whole point of the session
#: fleet is to skip that. But `dist.executor._placeable_grant` sizes the grant from *free*
#: capacity so the gang can be placed, and when a query's own map tasks (or the previous
#: fleet) already hold the cores it thins all the way to one core per worker. That fleet then
#: occupies the cluster, so the next sizing sees no free capacity either and thins again —
#: and because `_fleet._acquire_session_fleet` only ever respawned a fleet that was too *narrow*, a
#: 175-worker one-core fleet is never narrower than a 16-worker request and the process stays
#: on one-core workers for the rest of its life. Measured: TPC-H sf10 distributed went from
#: 27s for all 22 queries to over 20 minutes reaching q9.
#:
#: Half is deliberately loose. The comparison is against a grant that is itself derived from
#: live capacity, so it wobbles by a core or two between queries for reasons that are not a
#: pathology; respawning on that would trade the ratchet for churn. A factor of two only
#: fires on the collapse this exists to catch.
_FLEET_THINNESS_TOLERANCE = 0.5


def _fleet_is_too_thin(fleet: ShuffleFleet, wanted: float) -> bool:
    """Whether `fleet`'s per-worker grant has collapsed far below what this query wants.

    Both figures must be known and positive: a fleet spawned before the grant was recorded,
    or a query with no envelope, is left alone rather than respawned on a guess.
    """
    return bool(
        fleet.num_cpus > 0 and wanted > 0 and fleet.num_cpus < wanted * _FLEET_THINNESS_TOLERANCE
    )
