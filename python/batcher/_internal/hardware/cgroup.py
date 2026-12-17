"""cgroup file-format mechanics — the container limits that override what the host reports.

Everything a process can learn about its *own* restriction, as opposed to the machine it
happens to sit on. A Kubernetes pod or a Ray worker slice sees the host's core count and RAM
through every ordinary API while being throttled to a fraction of both, so each probe here
reads the cgroup hierarchy directly and reports the binding limit.

Pure file parsing plus memoization; the *policy* built on it (how many threads to start, how
much memory to budget) lives in `cpu` and `memory` beside it.
"""

from __future__ import annotations

import functools
import os
import time

from batcher._internal.hardware.sysfs import read_live_text
from batcher._internal.mathx import ceil_div

__all__ = [
    "cfs_quota_count",
    "cgroup_pressure",
    "cgroup_throttled_ratio",
    "cgroup_v2_dirs",
    "read_cgroup_bytes",
    "read_cgroup_stat",
    "read_psi",
    "reset_throttle_windows",
]


#: How long a sampled contention reading is reused before the cgroup files are re-read.
#:
#: The probes below are the only ones here that read a *changing* value, so they cannot be
#: memoized for the process lifetime the way the quota and hierarchy probes are. They were
#: therefore not memoized at all — and they run on every terminal op, costing up to twelve
#: `open`+parse round trips (four cgroup levels x three resources) plus `cpu.stat`. On a
#: minimal warm query that measured **~0.2-0.35 ms, about what executing the query itself
#: cost**, which is a real tax on the sub-second-small-query mandate.
#:
#: A short TTL is not a precision trade here, because none of these values is instantaneous
#: to begin with: PSI reports a **10-second** rolling average, and the throttling share is
#: measured over at least a second of CFS periods. Re-reading a 10-second average more than
#: four times a second cannot observe anything a quarter-second-old sample missed. 250 ms
#: still oversamples the underlying window by 40x, so every consumer sees the same verdict it
#: did before while the file reads collapse to a handful per second.
_CONTENTION_TTL_S = 0.25

#: Where the unified (v2) hierarchy is mounted: the host's root cgroup, or under a cgroup
#: namespace the container's own.
_V2_MOUNT = "/sys/fs/cgroup"


def _ttl_cached(fn):
    """Memoize a zero-argument probe for `_CONTENTION_TTL_S`, `lru_cache`-shaped.

    Exposes `cache_clear` so `reset_hardware_probes` clears it through exactly the same
    mechanism as every `functools.lru_cache` probe in this package — a test faking `/sys`
    resets one way, not two.
    """
    state: dict[str, object] = {"expires": 0.0, "value": None, "primed": False}

    @functools.wraps(fn)
    def wrapper():
        now = time.monotonic()
        if state["primed"] and now < state["expires"]:
            return state["value"]
        value = fn()
        state.update(expires=now + _CONTENTION_TTL_S, value=value, primed=True)
        return value

    def cache_clear() -> None:
        state.update(expires=0.0, value=None, primed=False)

    wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
    return wrapper


def _quota_cores(quota: int, period: int) -> int | None:
    """`ceil(quota / period)` cores, or `None` when either is non-positive (unlimited)."""
    if quota > 0 and period > 0:
        return max(1, ceil_div(quota, period))  # ceil-div
    return None


@functools.lru_cache(maxsize=8)
def _read_cgroup_v2_quota(base: str) -> int | None:
    """Cores the cgroup v2 ``<base>/cpu.max`` permits, or `None` when unlimited/absent.

    ``cpu.max`` is ``"<quota> <period>"``; a ``max`` quota means unlimited.

    Memoized per directory: the CFS quota is cgroup *configuration*, fixed for the
    process's lifetime in every deployment that sets one (a K8s limit, a Ray worker's
    slice), and `available_cpu_count` runs on every terminal op. Re-reading the file
    each time cost one `open`+`read` syscall pair per ancestry level per query for a
    value that never moves.
    """
    try:
        with open(os.path.join(base, "cpu.max")) as f:
            parts = f.read().split()
    except OSError:
        return None
    if len(parts) >= 1 and parts[0] != "max":
        try:
            period = int(parts[1]) if len(parts) > 1 else 100_000
            return _quota_cores(int(parts[0]), period)
        except ValueError:
            return None
    return None


@functools.lru_cache(maxsize=1)
def cgroup_v2_dirs() -> tuple[str, ...]:
    """Every cgroup v2 dir whose ``cpu.max`` can bind this process: mount root through leaf.

    The leaf comes from the process's own ``/proc/self/cgroup``. Root and leaf coincide inside a
    K8s pod (a cgroup *namespace* maps the pod's cgroup to the mount root) but diverge in a
    *delegated* cgroup with no namespace (a Ray worker under a systemd slice). cgroup v2 enforces
    the CFS bandwidth quota at **every** level, so the effective limit is the tightest ``cpu.max``
    anywhere in the chain — checking only the ends would miss a quota set on a parent slice.

    Resolved once and memoized: the CPU and memory probes read it on every terminal op, and a
    process cannot change the cgroup it belongs to while it runs. A tuple, not a list, so the
    memo cannot hand a mutable object to every caller (`reset_hardware_probes` clears it).

    Returns:
        Candidate cgroup v2 directories: the mount root first, then the leaf and each of its
        ancestors in *descending* depth, so the shallowest named cgroup comes last.

        Read every entry and combine them — `cfs_quota_count` takes the minimum, and so does
        `memory.swap_configured` — rather than stopping at the first one that answers. An
        earlier revision of this line said "leaf-most last", which is the reverse of what the
        loop below builds; a caller that trusted it wrote `reversed(...)` to reach the leaf
        and reached the outermost ancestor instead. Order is not load-bearing for a caller
        that reduces over the whole tuple, and that is the reason to be one.
    """
    dirs = ["/sys/fs/cgroup"]
    sub = ""
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                if line.startswith("0::"):  # the unified-hierarchy (v2) line
                    sub = line.rstrip().split("::", 1)[1]
                    break
    except OSError:
        # No `/proc` (macOS, a chroot): only the mount root can apply, and only if it exists.
        # This returned it unfiltered, so a host with neither listed a cgroup that is not there.
        pass
    parts = [p for p in sub.split("/") if p]
    # Under a namespace the reported path is the host's, and the mount shows the container's
    # cgroup at its root -- but not necessarily the process's own: an Anyscale node reports
    # `/anyscale/ctr_<id>/workers` for a Ray worker whose cgroup is `/sys/fs/cgroup/workers`,
    # capped at 75% of the container. Drop leading components until the path names a directory
    # under the mount, so that limit is read; the filter below otherwise left only the root,
    # and every envelope was sized to a third more memory than the process may use.
    skip = next(
        (k for k in range(len(parts)) if os.path.isdir("/sys/fs/cgroup/" + "/".join(parts[k:]))),
        0,
    )
    parts = parts[skip:]
    # Leaf first (most specific) down to the root; `cfs_quota_count` mins over all anyway.
    for i in range(len(parts), 0, -1):
        dirs.append("/sys/fs/cgroup/" + "/".join(parts[:i]))
    # Only the directories that exist. Under a cgroup *namespace* -- Docker, Kubernetes, and
    # this Anyscale host -- `/proc/self/cgroup` reports the path as the **host** sees it while
    # the mount shows that same cgroup at the root, so every path built above is absent. The
    # docstring anticipates root and leaf coinciding in a pod; what it does not say is that the
    # reported sub-path is then a host path that resolves to nothing.
    #
    # It reads as harmless -- a missing file yields `None` and the caller moves on -- and it is
    # not, because `_own_cgroup_dirs` treats a non-empty tuple as proof that this workload has
    # its own slice and never falls back to the mount root. So `memory.current` read `None` on
    # a box whose `/sys/fs/cgroup/memory.current` said 19.57 GiB, and every consumer of the
    # live footprint went quiet: the pressure signal that `spill_reason` calls "the one number
    # here that cannot be wrong the way an estimate can", and the OOM-kill history that is the
    # only *evidence*-based spill trigger. Both failed open, in containers, which is where they
    # matter.
    return tuple(d for d in dirs if os.path.isdir(d))


@functools.lru_cache(maxsize=1)
def cfs_quota_count() -> int | None:
    """Whole cores the cgroup CFS bandwidth quota permits, or `None` when unlimited/unavailable.

    cgroup v2 first (the tightest ``cpu.max`` across every dir in [`cgroup_v2_dirs`]), then
    v1 (``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``).

    Memoized for the same reason as `_read_cgroup_v2_quota`: off a quota'd cgroup this
    otherwise falls all the way through to two more `open` attempts on the v1 paths, on
    every terminal op, to conclude "no quota" again. The affinity mask — which *can* change
    at runtime — is deliberately left un-memoized in `available_cpu_count`.

    Returns:
        The quota in whole cores, or `None` when no quota binds this process.
    """
    v2 = [q for d in cgroup_v2_dirs() if (q := _read_cgroup_v2_quota(d)) is not None]
    if v2:
        return min(v2)  # the most restrictive limit in the hierarchy is the effective one
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:  # cgroup v1
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read().strip())
        return _quota_cores(quota, period)
    except (OSError, ValueError):
        pass  # no cgroup v1 quota files (or unparseable) -> fall through to the next probe
    return None


def read_cgroup_stat(base: str, name: str) -> dict[str, int]:
    """Parse a two-column ``key value`` cgroup stat file into a dict (empty when unreadable).

    Public within `_internal` because three unrelated readers want the same parser:
    `cgroup_throttled_ratio` here, Carbonite's page-cache term (``memory.stat``), and its
    OOM-kill / reclaim-throttle counters (``memory.events``). Those files share exactly this
    format, and a second copy of the parser is how one of them ends up handling a malformed
    line differently from the others.

    Args:
        base: The cgroup directory to read from.
        name: The stat file's name within it.

    Returns:
        The parsed counters, empty when the file is absent or unreadable.
    """
    # Through a held descriptor (`read_live_text`): the kernel's own `memory.stat` and
    # `memory.events` behind the pressure snapshot, re-read on every sampling window.
    text = read_live_text(os.path.join(base, name))
    if text is None:
        return {}
    try:
        return {
            parts[0]: int(parts[1])
            for line in text.splitlines()
            if len(parts := line.split()) == 2 and parts[1].isdigit()
        }
    except ValueError:
        return {}


#: Fewest CFS periods that make a throttling window: one second at the kernel's default 100 ms
#: period. A shorter window quantizes the share into halves and thirds, and the fan-out's
#: oversubscription figure, which reads it on every terminal op, would swing on that noise.
_MIN_THROTTLE_WINDOW_PERIODS = 10

#: Per cgroup directory: ``nr_periods`` and ``nr_throttled`` where the current window began,
#: and the throttled share measured over the last complete window.
_THROTTLE_WINDOWS: dict[str, tuple[int, int, float]] = {}


def reset_throttle_windows() -> None:
    """Forget every throttling window, so the next reading starts again from the counters."""
    _THROTTLE_WINDOWS.clear()


@_ttl_cached
def cgroup_throttled_ratio() -> float | None:
    """Share of recent CFS periods in which a quota throttled this process, or `None` if unknown.

    The question this answers is whether a quota is binding *now*, which is what separates a
    throttled container from an under-parallelized query. ``cpu.stat``'s counters run for the
    cgroup's whole life, so their plain ratio answered whether a quota had *ever* bound: a
    long-lived worker throttled during an earlier job kept reporting it for every query after.
    Each level is therefore measured over a window of at least `_MIN_THROTTLE_WINDOW_PERIODS`
    periods since the previous complete one. The first reading of a level, and a reading after
    its counters restart below the baseline because the cgroup was recreated, use the counters
    as they stand, since those are the only evidence and in the second case all recent.

    CFS throttles a whole subtree when any level of it runs out of quota, so the result is the
    **worst** level's share. Taking the first level that answered read the mount root's 1% for
    a worker throttled in 70% of its own periods.

    Sampled at most every `_CONTENTION_TTL_S`, far shorter than the shortest window.

    Returns:
        Throttled period fraction in [0, 1], or `None` when no level has a quota to report on.
    """
    v2 = [s for base in cgroup_v2_dirs() if (s := _recent_throttled_share(base)) is not None]
    if v2:
        return max(v2)
    # cgroup v1 keeps the identical counters under a per-controller mount point, so the v2
    # walk above never finds them: `cgroup_v2_dirs()` yields `/sys/fs/cgroup` and the v2 leaf
    # path, while v1's file is at `/sys/fs/cgroup/cpu/cpu.stat`. Without this branch throttling
    # was invisible on every cgroup v1 host — which is still what a large share of older
    # Kubernetes, EKS, and plain Docker deployments run — so a container being throttled to a
    # third of its quota reported *no* contention, and the fan-out and CPU-share loops both
    # read the resulting idle cores as "this workload does not want them".
    return _recent_throttled_share("/sys/fs/cgroup/cpu")


def _recent_throttled_share(base: str) -> float | None:
    """`base`'s throttled share over its most recent window, or `None` with no quota there."""
    stat = read_cgroup_stat(base, "cpu.stat")
    periods, throttled = stat.get("nr_periods", 0), stat.get("nr_throttled", 0)
    if periods <= 0:
        return None  # no CFS quota has ever applied at this level
    window = _THROTTLE_WINDOWS.get(base)
    if window is None or periods < window[0] or throttled < window[1]:
        share = throttled / periods  # first reading, or counters that restarted
    elif periods - window[0] >= _MIN_THROTTLE_WINDOW_PERIODS:
        share = (throttled - window[1]) / (periods - window[0])
    else:
        return window[2]  # this window has not filled yet: the last complete one stands
    _THROTTLE_WINDOWS[base] = (periods, throttled, share)
    return share


def cgroup_pressure() -> dict[str, float]:
    """Live PSI stall shares for cpu, memory, and io — the kernel's own contention verdict.

    Pressure Stall Information (``<cgroup>/{cpu,memory,io}.pressure``) is the one signal that
    says *a resource was short* rather than *a resource was busy*. High CPU utilization is
    healthy; a high CPU stall share means runnable threads sat waiting for a core that never
    came. The same distinction separates a memory-tight query still making progress from one
    thrashing reclaim, and a saturated disk from a fast one merely kept busy. Nothing else in
    the process tells those apart, which is why an over-parallelized plan and a co-tenant
    stealing the box look identical without it.

    Reads the ``some`` line's 10-second average as a fraction in [0, 1], per resource, from two
    places that are kept apart. ``cpu_stall``, ``memory_stall`` and ``io_stall`` come from this
    process's own leaf cgroup, or from the mount root when the process has no slice of its own
    (a cgroup namespace maps the pod's cgroup there). ``cpu_stall_parent`` and its siblings come
    from the nearest enclosing cgroup that reports one: they fold in every sibling's stalls,
    which this process neither caused nor can act on, so they are evidence of a contended
    neighbourhood and never stand in for the local figure. Reading the parent first is how an
    80% stall on a worker read as the 3% of the slice around it.

    A resource whose file is absent (PSI off, cgroup v1, not Linux) is omitted rather than
    reported as zero, which would read as "no pressure" when it means "no measurement".

    Sampled at most every `_CONTENTION_TTL_S`; see that constant for why a 10-second rolling
    average loses nothing to a quarter-second-old reading. A fresh dict per call, because the
    memo must not hand the same mutable mapping to every caller.

    Returns:
        The available stall shares, each in [0, 1], keyed by resource.
    """
    return dict(_cgroup_pressure_sampled())


@_ttl_cached
def _cgroup_pressure_sampled() -> dict[str, float]:
    """The TTL-sampled PSI read behind `cgroup_pressure` — never handed out directly."""
    dirs = cgroup_v2_dirs()
    # Leaf to root, explicitly: `cgroup_v2_dirs` lists the mount root first and then this
    # process's own path leaf-first, and reversing it visits the outermost ancestor first.
    chain = tuple(d for d in dirs if d != _V2_MOUNT) + tuple(d for d in dirs if d == _V2_MOUNT)
    out: dict[str, float] = {}
    for resource in ("cpu", "memory", "io"):
        name = f"{resource}.pressure"
        if chain and (local := _psi_some_avg10(os.path.join(chain[0], name))) is not None:
            out[f"{resource}_stall"] = local
        for base in chain[1:]:
            if (parent := _psi_some_avg10(os.path.join(base, name))) is not None:
                out[f"{resource}_stall_parent"] = parent
                break
    return out


def _psi_some_avg10(path: str) -> float | None:
    """The ``some avg10`` share from a PSI file as a fraction, or `None` when unreadable."""
    return read_psi(path).get("some_avg10")


def read_psi(path: str) -> dict[str, float]:
    """Every ``some``/``full`` stall average in one PSI file, as fractions in [0, 1].

    PSI reports each average as a *percentage*; this normalizes to [0, 1] so every contention
    signal in the codebase carries the same units. Keys are ``<line>_avg<window>`` —
    ``some_avg10``, ``full_avg10``, ``some_avg60``, and so on.

    The ``full`` line is the one that matters for memory and has no reader anywhere else:
    ``some`` means *at least one* task stalled, which a healthy memory-tight process does
    constantly as it faults pages in, while ``full`` means **every** runnable task was stalled
    at once — the whole cgroup made no progress. A container thrashing reclaim on its way to an
    OOM kill shows a rising ``full`` share for seconds beforehand, and that is the only warning
    the kernel gives that is early enough to act on: `memory.current` is already at the limit by
    then, because the limit is what the reclaim is defending.

    Args:
        path: The PSI file to read (``<cgroup>/memory.pressure``, ``/proc/pressure/memory``).

    Returns:
        The available stall shares, empty when PSI is off, the file is absent, or this is not
        Linux. Empty is deliberately distinct from all-zeros, which would read as "measured, no
        pressure" for a kernel that measured nothing.
    """
    out: dict[str, float] = {}
    text = read_live_text(path)
    if text is None:
        return out
    lines = text.splitlines()
    for line in lines:
        fields = line.split()
        if not fields or fields[0] not in ("some", "full"):
            continue
        for field in fields[1:]:
            name, _, raw = field.partition("=")
            if not name.startswith("avg"):
                continue
            try:
                out[f"{fields[0]}_{name}"] = max(0.0, min(1.0, float(raw) / 100.0))
            except ValueError:
                continue
    return out


def read_cgroup_bytes(path: str) -> int | None:
    """A byte-valued cgroup file, or `None` when absent, unlimited (`max`), or a v1 sentinel.

    Public within `_internal` because Carbonite's pressure monitor reads the same files.
    The *policy* above it is deliberately duplicated per layer (see `machine_memory_bytes`),
    but this parser is pure file-format mechanics with no layer-specific meaning — one copy.

    Args:
        path: The cgroup file to read.

    Returns:
        The byte value, or `None` when the file is absent, unlimited, or unparseable.
    """
    # A held-descriptor read: this is the cgroup charge the pressure ladder re-reads several
    # times per query, and the `open` was 90% of its cost. Still a live reading every call.
    text = read_live_text(path)
    if text is None:
        return None
    raw = text.strip()
    if raw in ("", "max"):
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    # cgroup v1 reports a near-2^63 sentinel when unlimited; treat huge/non-positive as none.
    if value <= 0 or value >= (1 << 62):
        return None
    return value
