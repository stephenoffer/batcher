"""Named fault-tolerance profiles for the distributed engine.

A profile is a bundle of fault-tolerance overrides applied on top of the library
defaults but *below* any value the user set explicitly. The ``"spot"`` profile
hardens the distributed retry/recovery budgets and failure-detection knobs for a
churning spot-node cluster, where the conservative defaults (tuned for a stable
on-demand cluster) retry too few times and notice a dropped peer too slowly.

Resolution runs once at every `Config` entry point (`batcher.config.config`), after
the env/file/programmatic layers are merged, so precedence is
``explicit override > profile > default``: a managed field still equal to its
default is the profile's to set; a field the user changed is left alone. Applying a
profile is idempotent.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import os
import sys

from batcher.config.config import (
    AUTOSCALE_WAIT_AUTO,
    Config,
    DistributedConfig,
    MetadataConfig,
)
from batcher.config.env import TRUE_TOKENS

__all__ = [
    "AUTOSCALE_WAIT_AUTO",
    "AUTOSCALE_WAIT_DEFAULT_S",
    "RESILIENCE_PROFILES",
    "apply_resilience_profile",
    "detect_autoscaling_environment",
    "detect_leased_allocation",
    "detect_managed_cluster",
    "detect_spot_environment",
    "preload_learned_store",
    "resolve_autoscale_wait",
    "resolve_learned_store",
]

# Default bounded autoscale wait (seconds) turned on for an autoscaling-capable cluster —
# the spot profile and the out-of-the-box auto-enable share this single value. Longer than
# a cloud node's boot time so a genuinely-launching node is not abandoned; the
# `autoscale_stall_s` grace window still bails fast on a fixed cluster that will not grow.
AUTOSCALE_WAIT_DEFAULT_S = 180.0

# Env vars whose presence marks a preemptible/spot node. The first group is an explicit
# opt-in (set by the launcher/Dockerfile); the second is a node-lifecycle hint some
# orchestrators surface. Detection is env-var only — never a metadata-service network
# call on a hot path — so a deployment with no signal sets `BATCHER_SPOT=1` (or passes
# `resilience="spot"`). Truthy means spot.
_SPOT_TRUE = TRUE_TOKENS | frozenset({"spot", "preemptible", "preempt"})
_SPOT_FLAG_VARS = ("BATCHER_SPOT", "RAY_SPOT")
_SPOT_LIFECYCLE_VARS = ("RAY_NODE_TYPE_NAME", "NODE_LIFECYCLE", "INSTANCE_LIFECYCLE")

# Explicit autoscaling opt-in/out flag (truthy → autoscaling; falsey → force fixed, even on
# a managed cluster) and the managed-cluster markers that imply an autoscaling-capable
# control plane. Even a rare fixed-size managed cluster bails fast via the stall window, so
# treating "managed cluster" as "can grow" is safe.
_AUTOSCALE_FLAG_VARS = ("BATCHER_AUTOSCALE", "RAY_AUTOSCALING")
# Managed Ray control planes, by platform. Batcher must behave the same on any of them, so
# this is a list of *equally-weighted* vendor markers, not a primary plus special cases:
#
#   * Anyscale sets `ANYSCALE_SESSION_ID`/`ANYSCALE_CLUSTER_ID` on every cluster.
#   * The KubeRay operator sets `RAY_CLUSTER_NAME` and `RAY_CLUSTER_NAMESPACE` on every
#     Ray pod it creates, and `RAY_USAGE_STATS_KUBERAY_IN_USE` to mark itself — this is
#     the on-prem / self-hosted / any-cloud Kubernetes case (EKS, GKE, AKS, OpenShift,
#     bare metal), which is where most non-managed Ray actually runs.
#   * `BATCHER_RAY_CLUSTER` is the escape hatch for a platform none of the above name —
#     a hand-rolled on-prem cluster, a vendor we have not seen. Set it to any non-empty
#     value and batcher attaches to the running cluster instead of starting a local one.
#
# Env-var only, no network call (see `detect_spot_environment`). Extend this tuple for a
# new platform; nothing else needs to change.
_MANAGED_AUTOSCALE_VARS = (
    "BATCHER_RAY_CLUSTER",
    "ANYSCALE_SESSION_ID",
    "ANYSCALE_CLUSTER_ID",
    "RAY_CLUSTER_NAME",
    "RAY_CLUSTER_NAMESPACE",
    "RAY_USAGE_STATS_KUBERAY_IN_USE",
)


def detect_leased_allocation() -> bool:
    """Whether this process runs under a wall-clock lease that will be killed at its end.

    A batch scheduler hands out a fixed lease rather than a preemption notice: a Slurm
    allocation ends at a time set when the job was submitted, and every process in it is
    killed then, with no metadata endpoint to poll and often no warning signal. That is
    the same *engineering* problem as a spot reclamation — finish or migrate before the
    node goes away — so it earns the same hardened budgets.

    True only when a deadline is actually discoverable, which is what keeps this honest.
    A Slurm job submitted with no time limit exports a saturated sentinel that
    `config.deadline` rejects, so it reads as unleased and is treated like any stable
    cluster. No network call, matching `detect_spot_environment`.
    """
    from batcher.config.deadline import deadline_epoch_s

    return deadline_epoch_s() is not None


def detect_spot_environment() -> bool:
    """Best-effort detection of a preemptible/spot environment from cheap local signals.

    True when an explicit spot flag env var is truthy, a node-lifecycle env var names a
    spot/preemptible instance, or the process runs under a wall-clock lease that will be
    killed at its end (`detect_leased_allocation` — a Slurm allocation with a time limit,
    or any launcher exporting `BATCHER_DEADLINE_EPOCH_S`). No network call (the cloud
    metadata service is avoided on the hot path). When detected and the user has not
    chosen a resilience profile, the config layer auto-selects ``"spot"`` so a job rides
    out preemption without tuning — while ``recovery_max_attempts`` etc. already give
    every job baseline recovery.
    """
    import os

    if any(os.environ.get(v, "").strip().lower() in _SPOT_TRUE for v in _SPOT_FLAG_VARS):
        return True
    if any(
        "spot" in os.environ.get(v, "").lower() or "preempt" in os.environ.get(v, "").lower()
        for v in _SPOT_LIFECYCLE_VARS
    ):
        return True
    return detect_leased_allocation()


def detect_autoscaling_environment() -> bool:
    """Best-effort detection of an autoscaling-capable cluster from cheap local signals.

    An explicit `BATCHER_AUTOSCALE` (or `RAY_AUTOSCALING`) flag is authoritative in *both*
    directions — truthy forces autoscaling on, falsey forces it off even on a managed
    cluster (the power-user opt-out). Absent that, a spot node is autoscaling by definition,
    and a managed-cluster marker (Anyscale) implies an autoscaler is present. No network
    call — env vars only, like `detect_spot_environment`. Used to auto-enable the bounded
    autoscale wait so a query fills the cluster it triggers a scale-up for, out of the box.
    """
    for var in _AUTOSCALE_FLAG_VARS:
        raw = os.environ.get(var)
        if raw is not None and raw.strip():
            return raw.strip().lower() in _SPOT_TRUE
    if detect_spot_environment():
        return True
    return detect_managed_cluster()


def detect_managed_cluster() -> bool:
    """Best-effort detection of a managed Ray control plane from cheap local signals.

    Covers Anyscale, any KubeRay-operated cluster (the on-prem / self-hosted / any-cloud
    Kubernetes case), and an explicit `BATCHER_RAY_CLUSTER` for a platform we do not name —
    see `_MANAGED_AUTOSCALE_VARS`. No platform is privileged: the signals are equivalent,
    so batcher behaves identically wherever it runs.

    When true and no Ray address is configured, batcher attaches to the *running* cluster
    (`ray.init(address="auto")`) instead of starting a local single-node Ray — the fix for
    a cluster that exports neither `RAY_ADDRESS` nor Ray's current-cluster pointer, where a
    bare `ray.init()` would silently strand a distributed job on one node. Env-var only (no
    network call), like `detect_spot_environment`; `_ensure_ray` still falls back to a local
    start if no cluster turns out to be reachable, so a false positive degrades rather than
    fails.
    """
    return any(os.environ.get(v, "").strip() for v in _MANAGED_AUTOSCALE_VARS)


def resolve_autoscale_wait(cfg: Config) -> Config:
    """Resolve the `AUTOSCALE_WAIT_AUTO` sentinel to a concrete wait budget, so out of the
    box a query fills the cluster it triggers a scale-up for with no tuning.

    Only the sentinel (`-1`, the library default) is resolved — an explicit value wins,
    including `0` to disable the wait even on an autoscaling cluster (the spot profile
    likewise sets a concrete value upstream). The sentinel becomes the bounded default wait
    on an autoscaling-capable cluster (`detect_autoscaling_environment`) and `0` (off) on a
    fixed or non-cloud one, so the runtime only ever sees a concrete `>= 0` and single-node
    / CI runs stay non-blocking. Pure scheduling — the result is identical either way; the
    power-user opt-out is an explicit `autoscale_wait_s=0` or `BATCHER_AUTOSCALE=0`.
    """
    if cfg.distributed.autoscale_wait_s != AUTOSCALE_WAIT_AUTO:
        return cfg
    wait = AUTOSCALE_WAIT_DEFAULT_S if detect_autoscaling_environment() else 0.0
    return cfg.replace(distributed=dataclasses.replace(cfg.distributed, autoscale_wait_s=wait))


def resolve_learned_store(cfg: Config) -> Config:
    """On a managed cluster, keep a still-default learned-stats store past the process.

    The spot profile already does this (`apply_resilience_profile`), but a managed cluster on
    on-demand nodes keeps the ``"default"`` profile, and there the store stayed in-process:
    every job on a long-lived Anyscale cluster planned from nothing, and the shared location
    the cluster exports went unused. Same upgrade as the spot profile's (`_durable_metadata`),
    for the same still-default store only, so an explicit backend is never overridden. Off a
    managed cluster nothing changes.

    Examples:
        .. doctest::

            >>> from batcher.config import Config, MetadataConfig
            >>> from batcher.config.profiles import resolve_learned_store
            >>> pinned = Config().replace(metadata=MetadataConfig(backend="sqlite"))
            >>> resolve_learned_store(pinned).metadata.backend  # an explicit backend stays
            'sqlite'

    Args:
        cfg: The config being resolved.

    Returns:
        `cfg`, with a SQLite learned-stats store on a managed cluster whose store was still
        the default.
    """
    return _durable_metadata(cfg) if detect_managed_cluster() else cfg


#: Whether `preload_learned_store` loads anything here: the library conflict it avoids is Linux's.
_PRELOAD_SQLITE = sys.platform.startswith("linux")


def preload_learned_store() -> None:
    """Load `sqlite3` now, on Linux, where the environment will give this process a SQLite store.

    `resolve_learned_store` on a managed cluster and the spot profile on a preemptible node
    both upgrade the learned-stats store to SQLite, and on a conda Python (the stock Ray image)
    that store opens only if `sqlite3` loads before pyarrow: `_sqlite3` links an ICU that needs
    `CXXABI_1.3.15`, pyarrow loads the system libstdc++, which lacks it, and once that is in the
    process `import sqlite3` fails for good, so the store fell back to in-process on every node
    and learned nothing across runs. `batcher.__getattr__` calls this before the first public
    name loads anything. Off those clusters nothing is loaded, so a query on the default
    in-process store never needs `sqlite3`.
    """
    if _PRELOAD_SQLITE and (detect_managed_cluster() or detect_spot_environment()):
        with contextlib.suppress(ImportError):
            importlib.import_module("sqlite3")


# The set of valid `DistributedConfig.resilience` values (validated in
# `config.validation`). ``"default"`` is the identity profile.
RESILIENCE_PROFILES: frozenset[str] = frozenset({"default", "spot"})

# The ``"spot"`` profile's distributed fault-tolerance overrides. Each is stronger
# than the on-demand default: enough actor restarts and recompute rounds to ride out
# repeated preemption, a backoff base that spaces recovery so a preemption *wave* is
# not retried in a tight loop, HTTP/2 keepalive on to detect a silently-dropped
# connection well before the idle timeout, and one speculative backup so a
# degraded-but-alive node cannot stall a shuffle barrier. `autoscale_wait_s` is turned
# on because a spot cluster *is* an autoscaling one — a stage that over-asks should
# briefly wait for the autoscaler to bring up replacement nodes (spot capacity churns)
# rather than immediately clamping to the shrunken current capacity and running
# under-provisioned. Longer than a node's boot time.
_SPOT_DISTRIBUTED: dict[str, object] = {
    "actor_max_restarts": 4,
    "actor_max_task_retries": 3,
    "task_max_retries": 4,
    "recovery_max_attempts": 6,
    "recovery_backoff_base_s": 1.0,
    "flight_keepalive_s": 20.0,
    "speculation_max_backups": 1,
    "fleet_max_attempts": 6,
    "autoscale_wait_s": AUTOSCALE_WAIT_DEFAULT_S,
    # Deliberately NOT raising `shuffle_replication`, though a preemption is the expected
    # event here and a replica would spare a map recompute. Replication above 1 currently
    # drops one worker's share of the rows when a worker is lost (a silently wrong answer,
    # not an error), while replication off recovers exactly -- recorded, unfixed, in
    # `tests/integration/test_shuffle_replication.py` and reproduced on a 3-node cluster.
    # This profile is auto-selected on preemptible environments, so enabling it here put
    # the wrong answer in front of users who never asked for replication. Restore
    # `"shuffle_replication": 2` once that test passes.
}

# Env vars naming a durable, cross-node location for learned stats, in priority order. The
# first is batcher's explicit override (a URL `pyarrow.fs` resolves: `s3://`, `gs://`,
# `file://`, ...); the second is a managed cluster's persistent artifact storage, which
# survives cluster restarts and driver moves. On a spot cluster the driver itself can be
# preempted and reschedule onto a different node, so a store kept only on its node loses
# everything learned; the snapshot at the shared location is what a new node starts from.
_METADATA_URI_VARS = ("BATCHER_METADATA_URI", "ANYSCALE_ARTIFACT_STORAGE")


def _durable_metadata_uri() -> str | None:
    """A cross-node object-storage root for learned stats, discovered from the env.

    Returns an explicit `BATCHER_METADATA_URI` verbatim, or the managed cluster's
    artifact-storage root with a `batcher-metadata` sub-prefix so batcher's objects don't
    collide with other artifacts written under the same root. `None` when no shared location
    is known.
    """
    for var in _METADATA_URI_VARS:
        val = os.environ.get(var, "").strip()
        if val:
            root = val.rstrip("/")
            return root if var == "BATCHER_METADATA_URI" else f"{root}/batcher-metadata"
    return None


def _durable_metadata(cfg: Config) -> Config:
    """Upgrade a still-default in-process learned-stats store to one that outlives the driver.

    Only fires when the backend is still the library default (`in_process`), so an explicit
    backend is preserved. It becomes SQLite, kept as a file on the driver's node, and when a
    shared location is known that file is a working copy of ``<location>/metadata.db``: pulled
    when a new node opens it, pushed while it changes and at exit
    (`metadata.backends.snapshot`). So learning carries from one job to the next on a
    long-lived cluster, and through the shared location from one cluster to the next.

    A `uri` set beside the default backend is that location. The in-process store reads no
    `uri`, and `BATCHER_METADATA_URI`, the variable that names the location, is also the
    environment's spelling of `metadata.uri`: requiring it unset meant the variable that names
    a location turned the upgrade off.

    This was one object-storage object per key. On a stock Ray image that could not open at
    all (it needs `s3fs`), so a managed cluster learned nothing across processes, and opened,
    it would have put a network round trip on the driver for every operator a query records.
    """
    if cfg.metadata.backend != MetadataConfig().backend:
        return cfg
    root = cfg.metadata.uri or _durable_metadata_uri()
    uri = None if root is None else f"{root.rstrip('/')}/metadata.db"
    return cfg.replace(metadata=dataclasses.replace(cfg.metadata, backend="sqlite", uri=uri))


def apply_resilience_profile(cfg: Config) -> Config:
    """Overlay the selected resilience profile's defaults onto `cfg`.

    Returns `cfg` unchanged for the ``"default"`` profile. For ``"spot"``, each
    managed field still at its library default is raised to the profile's value while
    a field the user set explicitly is preserved (``explicit > profile > default``).
    This also upgrades a still-default in-process learned-stats store to a SQLite file kept
    in step with a shared location when one is discoverable (see `_durable_metadata`), so
    cross-run learning survives the process and, through that location, a driver
    rescheduling onto another node.
    Idempotent — applying twice yields the same config.

    Examples:
        .. doctest::

            >>> import dataclasses
            >>> from batcher.config import Config
            >>> from batcher.config.profiles import apply_resilience_profile
            >>> spot = Config().replace(
            ...     distributed=dataclasses.replace(
            ...         Config().distributed, resilience="spot"
            ...     )
            ... )
            >>> apply_resilience_profile(spot).distributed.actor_max_restarts
            4
    """
    if cfg.distributed.resilience == "default":
        return cfg
    baseline = DistributedConfig()
    overrides = {
        name: value
        for name, value in _SPOT_DISTRIBUTED.items()
        if getattr(cfg.distributed, name) == getattr(baseline, name)
    }
    if overrides:
        cfg = cfg.replace(distributed=dataclasses.replace(cfg.distributed, **overrides))
    # Durable cross-run learning, only for a still-default store (see `_durable_metadata`).
    return _durable_metadata(cfg)
