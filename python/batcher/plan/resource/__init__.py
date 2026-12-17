"""Resource contracts between Kyber (optimizer), Carbonite (resource manager), and `dist`.

Kyber annotates each physical operator with the resources it expects to need
(`ResourceBounds`); Carbonite validates the plan against the machine or cluster and returns a
`FeasibilityVerdict`, whose counter-offer Kyber can re-plan around — closing the
optimizer/resource loop without either layer importing the other. `SchedulingEnvelope` is the
per-task grant that falls out, and `HardwareProfile` (with the fleet's `ClusterShape`) is the
hardware all of it is sized against. `StorageLevel` is the same shape of contract for the
result cache: `api` states which media a cached result may occupy, Carbonite honors it.
`Constraint` says what kind of bound a number is (a hard cap, a reservation, a soft trigger, a
desired value or a user's pin), and `negotiate` settles them or refuses a request whose pins
cannot all hold.

A façade: every name below is defined in a sibling module and re-exported here, so
`batcher.plan.resource` remains the one import path.
"""

from __future__ import annotations

from batcher.plan.resource.bounds import (
    CAPACITY_ANY,
    CAPACITY_ON_DEMAND,
    CAPACITY_PREFERENCES,
    CAPACITY_SPOT,
    FeasibilityVerdict,
    ResourceBounds,
    SchedulingEnvelope,
)
from batcher.plan.resource.cluster import ClusterShape, NodeShape
from batcher.plan.resource.constraints import Constraint, Settlement, negotiate
from batcher.plan.resource.fleet_plan import (
    WorkerSlot,
    is_heterogeneous,
    plan_worker_slots,
)
from batcher.plan.resource.hardware import HardwareProfile
from batcher.plan.resource.locality import LocalityShares
from batcher.plan.resource.storage import StorageLevel

__all__ = [
    "CAPACITY_ANY",
    "CAPACITY_ON_DEMAND",
    "CAPACITY_PREFERENCES",
    "CAPACITY_SPOT",
    "ClusterShape",
    "Constraint",
    "FeasibilityVerdict",
    "HardwareProfile",
    "LocalityShares",
    "NodeShape",
    "ResourceBounds",
    "SchedulingEnvelope",
    "Settlement",
    "StorageLevel",
    "WorkerSlot",
    "is_heterogeneous",
    "negotiate",
    "plan_worker_slots",
]
