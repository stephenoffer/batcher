"""What this process may actually allocate — host RAM, the cgroup cap, and live headroom.

"How much memory is there" is three different questions on a modern box, and conflating
them has bitten the engine each way. The host's RAM is not the ceiling when a cgroup limit
is lower. `memory.current` is not usage, because it counts reclaimable page cache. And the
free figure `psutil` reports is the *machine's*, not the container's.

Each answer is cached at the lifetime it is stable for: host RAM cannot change for the
process, so it is memoized; the cgroup cap is re-read on a one-second TTL, because a
Kubernetes in-place pod resize rewrites `memory.max` under a running process; the live
available reading and the reclaimable
page-cache term are re-sampled on a short (50 ms) TTL; the cgroup's raw charge — the figure
the OOM-killer acts on — is re-read on a 1 ms window, wide enough only to let the components
deciding about one query share a read and far too narrow to hide a real change.

Separated from `pressure` so the classification ladder there reads as policy, with the OS
archaeology it rests on in one place beneath it.
"""

from __future__ import annotations

import functools
import os
import time

from batcher._internal.hardware import cgroup_v2_dirs, machine_memory_bytes, read_cgroup_bytes
from batcher._internal.hardware.cgroup import read_cgroup_stat
from batcher._internal.hardware.sysfs import read_live_text
from batcher.config import active_config

__all__ = [
    "CGROUP_LIMIT_TTL_SECONDS",
    "ROUND_COALESCE_SECONDS",
    "SAMPLE_TTL_SECONDS",
    "available_bytes",
    "cap_to_cgroup_headroom",
    "cgroup_current_bytes",
    "cgroup_limit_bytes",
    "effective_limit_bytes",
    "outer_cgroup_used_fraction",
    "proc_meminfo_available",
    "process_file_backed_bytes",
    "process_rss_bytes",
    "read_available_bytes",
    "reset_memory_sampling",
    "total_memory_bytes",
]

# How long a live OS memory reading (`psutil.virtual_memory().available`) is reused
# before it is re-sampled. Reading it costs a `/proc` parse (~60 µs) — a real slice of
# the control plane's per-query cost on sub-second queries — yet the figure it returns
# does not move on a µs/ms timescale, and every Carbonite memory decision reacts at
# pipeline-breaker granularity (coarser than this by orders of magnitude). Sharing one
# sample across the decisions of a query, and across the back-to-back queries of an
# interactive session, therefore costs nothing in accuracy: a change is still observed
# within one window, and the live buffer-pool / footprint pressure reads (cheap, and
# left un-cached) still catch a real spike instantly. A stale reading can only make
# admission a touch conservative (older = smaller available), never over-admit unsafely.
SAMPLE_TTL_SECONDS = 0.05

# Single-slot TTL cache for the live available-bytes reading: `(monotonic_deadline, value)`.
_available_cache: tuple[float, int] | None = None

# Single-slot TTL cache for the cgroup page-cache term, on the same window and for the same
# reason: `(monotonic_deadline, value)`. See `_cgroup_file_cache_bytes`.
_file_cache_cache: tuple[float, int] | None = None

# How long the *raw* cgroup charge is reused. Two orders of magnitude below
# `SAMPLE_TTL_SECONDS`, because this is not a sampling window: it is only wide enough to
# let the components deciding about one query share a single read. See `_cgroup_total_bytes`.
ROUND_COALESCE_SECONDS = 0.001

# Single-slot coalescing cache for the raw charge: `(monotonic_deadline, value)`.
_total_cache: tuple[float, int | None] | None = None

# How long the cgroup memory cap is reused. It is not fixed for a container's lifetime:
# Kubernetes in-place pod resize (on by default since 1.33) rewrites `memory.max` under a
# running process, and a cap cached forever kept admission granting against the old, larger
# limit until the kernel OOM-killed the worker. A second is far longer than any admission
# decision and far shorter than a resize takes to matter, so the read stays off the hot path.
CGROUP_LIMIT_TTL_SECONDS = 1.0

# Single-slot TTL cache for the cgroup cap: `(monotonic_deadline, value)`.
_limit_cache: tuple[float, int | None] | None = None

# Single-slot TTL cache for the limited cgroup levels, on the cap's window:
# `(monotonic_deadline, respect_high, levels)`. See `_limited_levels`.
_levels_cache: tuple[float, bool, tuple[tuple[str, int], ...]] | None = None

# Single-slot TTL cache for the other levels' usage: `(monotonic_deadline, usage)`.
_outer_cache: tuple[float, tuple[tuple[int, int], ...]] | None = None

# Where cgroup v2 is mounted; the level charged when no level carries a limit.
_V2_ROOT = "/sys/fs/cgroup"


def reset_memory_sampling() -> None:
    """Drop every memoized memory reading, so the next sample re-reads the OS.

    For tests that patch the underlying OS readers. This must clear every memoized *ceiling*
    too, not just the live samples: they are the figures memoized with `functools.lru_cache`,
    so a reset that only cleared the module globals left them pinned to whatever the first
    test in the process observed. Since the ceiling is a min over all of them, a stale one
    silently overrode every later patch — the reset appeared to work while the number it was
    supposed to refresh never moved.
    """
    global _available_cache, _file_cache_cache, _total_cache, _limit_cache
    global _levels_cache, _outer_cache
    from batcher.carbonite.memory.kernel import reset_kernel_sampling

    _available_cache = None
    _file_cache_cache = None
    _total_cache = None
    _limit_cache = None
    _levels_cache = None
    _outer_cache = None
    # `total_memory_bytes` now delegates to the neutral probe, which memoizes the whole
    # ceiling — so clearing only this module's caches would leave it pinned.
    machine_memory_bytes.cache_clear()
    # The kernel snapshot (`memory.high`, `memory.events`, PSI) is sampled on its own TTL and
    # now feeds `effective_limit_bytes`, so a reset that left it cached would keep the same
    # silent-override failure this function's docstring describes for the cgroup cap.
    reset_kernel_sampling()


def cgroup_limit_bytes() -> int | None:
    """The container memory limit from cgroup v2 (`memory.max`) or v1
    (`memory.limit_in_bytes`), or `None` when unlimited / not in a cgroup.

    A container's cgroup cap is the *real* ceiling — the host's RAM is not — so
    honoring it is what stops the engine over-admitting and getting OOM-killed by
    the kernel.

    Cached on `CGROUP_LIMIT_TTL_SECONDS`: this is read on every admission check, so
    re-opening `memory.max` per query is pure hot-path I/O, but the cap is *not* fixed for
    a container's lifetime — an in-place pod resize lowers it under a running process, and
    a cap memoized forever kept admitting against the old one.

    Like the CPU quota, the limit can be set at any level of the cgroup v2 hierarchy — the
    process's own leaf (a namespaced pod), a parent slice (a non-namespaced Ray worker), or
    the mount root — so the effective cap is the tightest `memory.max` across the whole
    ancestry (`cgroup_v2_dirs`), not just the root. v1 keeps its single well-known path.
    """
    global _limit_cache
    now = time.monotonic()
    cached = _limit_cache
    if cached is not None and now < cached[0]:
        return cached[1]
    value = _read_cgroup_limit_bytes()
    _limit_cache = (now + CGROUP_LIMIT_TTL_SECONDS, value)
    return value


def _read_cgroup_limit_bytes() -> int | None:
    """One uncached read of the tightest cgroup memory cap; see `cgroup_limit_bytes`."""
    limits = [
        v for d in cgroup_v2_dirs() if (v := read_cgroup_bytes(os.path.join(d, "memory.max")))
    ]
    if limits:
        return min(limits)
    return read_cgroup_bytes("/sys/fs/cgroup/memory/memory.limit_in_bytes")  # cgroup v1


def _limited_levels() -> tuple[tuple[str, int], ...]:
    """Every cgroup v2 level that caps this process, as `(directory, limit)`, tightest first.

    A limit and the usage held against it have to come from the *same* cgroup. The limit was
    the tightest anywhere in the ancestry while the usage was always the mount root's, and
    those are different cgroups wherever the process sits below the root: a Ray worker capped
    in `/sys/fs/cgroup/workers` was charged for everything else in the container, and one
    under a systemd slice was charged nothing, because the host's root publishes no
    `memory.current`, so its cap was dropped and admission went by the host's free memory.

    The level's limit is `memory.max`, or `memory.high` where that is lower and the config
    respects it, matching `effective_limit_bytes`. Cached on `CGROUP_LIMIT_TTL_SECONDS`.
    """
    global _levels_cache
    respect_high = active_config().memory.respect_cgroup_high
    now = time.monotonic()
    cached = _levels_cache
    if cached is not None and now < cached[0] and cached[1] == respect_high:
        return cached[2]
    names = ("memory.max", "memory.high") if respect_high else ("memory.max",)
    levels = []
    for base in cgroup_v2_dirs():
        caps = [v for n in names if (v := read_cgroup_bytes(os.path.join(base, n))) is not None]
        if caps:
            levels.append((base, min(caps)))
    # Of two equal limits the outer one (the shorter path) wins: it is charged at least as much.
    value = tuple(sorted(levels, key=lambda level: (level[1], len(level[0]))))
    _levels_cache = (now + CGROUP_LIMIT_TTL_SECONDS, respect_high, value)
    return value


def _charged_dir() -> str:
    """The cgroup v2 directory whose usage is held against the binding limit."""
    levels = _limited_levels()
    return levels[0][0] if levels else _V2_ROOT


def _outer_usage() -> tuple[tuple[int, int], ...]:
    """`(limit, unreclaimable usage)` of every limited level *other* than the tightest.

    The tightest limit is not always the one that is nearly full: a worker slice with most of
    its own cap free can sit in a container its siblings have filled, and the kernel kills at
    whichever is reached first. Re-sampled on `SAMPLE_TTL_SECONDS`, for the reason
    `_cgroup_file_cache_bytes` is.
    """
    global _outer_cache
    now = time.monotonic()
    if _outer_cache is not None and now < _outer_cache[0]:
        return _outer_cache[1]
    usage = []
    for base, limit in _limited_levels()[1:]:
        total = read_cgroup_bytes(os.path.join(base, "memory.current"))
        if total is not None:
            cache = _reclaimable_cache(read_cgroup_stat(base, "memory.stat"))
            usage.append((limit, max(0, total - cache)))
    _outer_cache = (now + SAMPLE_TTL_SECONDS, tuple(usage))
    return _outer_cache[1]


def outer_cgroup_used_fraction() -> float:
    """How full the fullest limited cgroup above the binding one is, `0.0` without one."""
    return max((used / limit for limit, used in _outer_usage() if limit > 0), default=0.0)


def _reclaimable_cache(stat: dict[str, int], cache: str = "file", shmem: str = "shmem") -> int:
    """The page cache in a `memory.stat` that the kernel can drop, without shared memory.

    The kernel files tmpfs and shared mappings under page cache too, and they are not cache:
    nothing on disk backs them, so they stay until freed or swapped. Ray's object store is one,
    so counting it as reclaimable offered a query memory the store was already holding.
    """
    return max(0, stat.get(cache, 0) - stat.get(shmem, 0))


def _cgroup_file_cache_bytes() -> int:
    """Droppable page cache charged to this cgroup, 0 if unknown (see `_reclaimable_cache`).

    Re-sampled on `SAMPLE_TTL_SECONDS`, the same window `available_bytes` uses, because
    reading it means opening and line-scanning `memory.stat` (~50 fields) and the two
    readers that want a pressure level — morsel sizing and the spill gate — ask on every
    terminal op. Only the *subtracted* term is windowed: `memory.current` itself, the
    number the OOM-killer acts on, is still read fresh on every call, so the safety-critical
    signal keeps full resolution. A stale cache figure can only shift the reported usage by
    however much reclaimable cache moved inside one 50 ms window, and cache is by
    definition the part the kernel gives back before anything is killed.
    """
    global _file_cache_cache

    now = time.monotonic()
    if _file_cache_cache is not None and now < _file_cache_cache[0]:
        return _file_cache_cache[1]
    value = _read_cgroup_file_cache_bytes()
    _file_cache_cache = (now + SAMPLE_TTL_SECONDS, value)
    return value


def _read_cgroup_file_cache_bytes() -> int:
    """The uncached `memory.stat` read behind `_cgroup_file_cache_bytes`."""
    # Not this cgroup version, or not in a cgroup at all, reads as an empty mapping. Both being
    # empty is the normal case off Linux.
    v2 = read_cgroup_stat(_charged_dir(), "memory.stat")
    if v2:
        return _reclaimable_cache(v2)
    v1 = read_cgroup_stat("/sys/fs/cgroup/memory", "memory.stat")
    return _reclaimable_cache(v1, "total_cache", "total_shmem")


def cgroup_current_bytes() -> int | None:
    """The binding cgroup's *unreclaimable* memory, or `None` when not in a cgroup.

    Read from the level whose limit binds (`_limited_levels`), so it is comparable with
    `effective_limit_bytes`; from the mount root where nothing is limited.

    `memory.current` is routinely mistaken for the OOM number, and is not: it counts
    anonymous memory **plus every clean file page the kernel happens to be caching**. Cache is
    reclaimable — dropped long before anything is OOM-killed — so charging it as pressure
    reads a box that has merely *read files* as one about to die. Measured on a 30 GiB host
    after loading TPC-H: 24.3 GiB "current", of which 15.3 GiB was cache. That pinned the
    monitor at ELEVATED, which halves every morsel (`_MORSEL_PRESSURE_FACTORS`) — a 7%
    throughput loss for the whole run, invisible to every correctness test.

    Subtracting the cache costs the guard nothing, because the two are disjoint: what it exists
    to see (the Flight shuffle store, off-pool pyarrow buffers) is **anonymous** and stays
    counted; what is subtracted is cache that was never the engine's. The remainder
    (anon + shmem + slab + sock) is what the kernel cannot get back — the figure the OOM-killer
    acts on.
    """
    total = _cgroup_total_bytes()
    if total is None:
        return None
    return max(0, total - _cgroup_file_cache_bytes())


def _cgroup_total_bytes() -> int | None:
    """The raw cgroup charge, anonymous **and** cached — `memory.current` / `usage_in_bytes`.

    Not a pressure signal on its own; see `cgroup_current_bytes`.

    Coalesced over `ROUND_COALESCE_SECONDS`. This is deliberately *not* the 50 ms sampling
    window the available-bytes reading uses: it exists only so the several components that
    each ask for the pressure level while making decisions about the *same* query — morsel
    sizing and the spill gate, microseconds apart — read the file once between them instead
    of once each. At a millisecond the reading is still fresh by every timescale a memory
    decision reacts on, and nothing can allocate enough to change the verdict inside it.
    """
    global _total_cache

    now = time.monotonic()
    if _total_cache is not None and now < _total_cache[0]:
        return _total_cache[1]
    value: int | None = None
    for path in (
        os.path.join(_charged_dir(), "memory.current"),
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        value = read_cgroup_bytes(path)
        if value is not None:
            break
    _total_cache = (now + ROUND_COALESCE_SECONDS, value)
    return value


def cap_to_cgroup_headroom(host_available: int) -> int:
    """Clamp a host-wide available figure to what this container may still allocate.

    `psutil`/`/proc` report the *machine's* free RAM, but a cgroup-limited container (the norm
    under Kubernetes/Ray) OOMs at `memory.max`, not at host exhaustion — on a 184 GB host an
    8 GB container would otherwise read ~180 GB free and over-admit into a kill. The real
    headroom is `limit - current`, where `current` excludes the reclaimable page cache (see
    `cgroup_current_bytes`) — cache the kernel will evict on demand is headroom, not usage.
    Take the smaller of that and the host figure. No cgroup cap (bare metal / unlimited)
    leaves the reading untouched.

    The `limit` here is the **effective** ceiling, not `memory.max` alone: where cgroup v2
    publishes a lower `memory.high` the kernel throttles every allocating task into direct
    reclaim at that point, so memory above it is not headroom in any sense a query can use.
    Under Kubernetes memory QoS the two differ by the whole request-to-limit gap, and budgeting
    to `memory.max` there plans a query into a band it will spend its entire life being slept
    in. `memory.respect_cgroup_high` turns this off; it is inert where `memory.high` is unset.
    """
    limit = effective_limit_bytes()
    if limit is None:
        return host_available
    current = cgroup_current_bytes()
    if current is None:
        return host_available
    rooms = [max(0, cap - used) for cap, used in ((limit, current), *_outer_usage())]
    return min(host_available, *rooms)


def effective_limit_bytes() -> int | None:
    """The cgroup ceiling that binds this process, or `None` when none does.

    `memory.max` alone unless the config opts into the `memory.high` throttle threshold and
    one is published, in which case the lower of the two. Kept beside the other cgroup readers
    rather than in `kernel` so the one function that clamps headroom reads a single figure.

    Returns:
        The binding ceiling in bytes, or `None` outside a cgroup.
    """
    limit = cgroup_limit_bytes()
    if not active_config().memory.respect_cgroup_high:
        return limit
    from batcher.carbonite.memory.kernel import cgroup_high_bytes

    high = cgroup_high_bytes()
    candidates = [v for v in (limit, high) if v is not None]
    return min(candidates) if candidates else None


def process_rss_bytes() -> int | None:
    """This process's resident set size (RSS), or `None` when no reader is available.

    RSS captures the engine's true footprint — the Flight `PartitionStore`, pyarrow
    buffers, everything — not just the buffer pool's accounted reservations. It is the
    safety-critical half of `_engine_used_fraction` wherever there is no cgroup charge to
    read (bare metal, a laptop), so it is read on every pressure check there.

    `/proc/self/statm` first, `psutil` only where that file does not exist (macOS,
    Windows). On Linux the two are the same number — `psutil.Process().memory_info().rss`
    *is* statm's resident field times the page size — but psutil builds a `Process` and
    re-opens the file on every call, which measured **135 us** against a held-descriptor
    read of the file itself (`sysfs.read_live_text`), a live reading either way.

    Returns:
        Resident bytes, or `None` when no reader is available.
    """
    rss = _proc_statm_rss_bytes()
    if rss is not None:
        return rss
    try:
        import psutil
    except ImportError:
        return None
    try:
        return int(psutil.Process().memory_info().rss)
    except (OSError, ValueError, AttributeError):
        return None


def _proc_statm_rss_bytes() -> int | None:
    """RSS from `/proc/self/statm` (Linux), in bytes, or `None` if unreadable.

    Field two of `statm` is the resident set in pages. It costs one small read and needs
    no dependency.
    """
    return _statm_field_bytes(1)


def process_file_backed_bytes() -> int | None:
    """The resident pages of this process that are mapped files, or `None` off Linux.

    Field three of `/proc/self/statm`: resident pages backed by a file or shared memory --
    the engine's own library, a memory-mapped Arrow or Parquet read, a shared-memory object
    store mapped in. They are part of the resident set and of no reservation, and unlike
    anonymous memory the kernel can drop a clean one and read it back, so a diagnosis has to
    tell them apart from the anonymous rest. No portable reader exists elsewhere.

    Returns:
        File-backed resident bytes, or `None` when `/proc/self/statm` is unreadable.
    """
    return _statm_field_bytes(2)


def _statm_field_bytes(index: int) -> int | None:
    """Field `index` of `/proc/self/statm`, in bytes, or `None` if unreadable."""
    raw = read_live_text("/proc/self/statm")
    if raw is None:
        return None
    try:
        return int(raw.split()[index]) * _page_size()
    except (ValueError, IndexError):
        return None


@functools.lru_cache(maxsize=1)
def _page_size() -> int:
    """The VM page size, which cannot change while the process runs."""
    return os.sysconf("SC_PAGE_SIZE")


def total_memory_bytes() -> int:
    """The memory ceiling every admission and pressure decision is taken against.

    Delegates to `_internal.hardware.machine_memory_bytes`, which is the one implementation
    of "how much memory may this process actually have": host RAM less reserved hugepages,
    every cgroup cap in the ancestry including `memory.high`, the batch scheduler's grant, and
    `RLIMIT_AS`.

    It used to compute its own, and the two had drifted — this copy missed reserved hugepages
    and the `memory.high` throttle threshold, so on a node with either one Carbonite admitted
    against memory the planner already knew was not there. The layer that was wrong is the one
    that decides whether to spill, which is the worst place for the two views to differ.

    Falls back to `MemoryConfig.default_total_bytes` (one home for the fallback) when the OS
    reports nothing at all. The underlying probe is memoized for the process — every figure it
    reads is fixed for a container's lifetime — while this is read on every admission and
    pressure check.
    """
    return machine_memory_bytes() or active_config().memory.default_total_bytes


def proc_meminfo_available() -> int | None:
    """`MemAvailable` from `/proc/meminfo` (Linux), or `None` if unreadable.

    The without-psutil fallback so memory governance still senses real pressure on
    Linux containers where the optional dep isn't installed."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024  # kB → bytes
    except (OSError, ValueError, IndexError):
        return None
    return None


def available_bytes() -> int:
    """Available RAM, served from a short-TTL sample (see `SAMPLE_TTL_SECONDS`).

    The underlying `psutil.virtual_memory()` (or `/proc` fallback) read is the single most
    expensive step in a per-query Carbonite decision. A change is still picked up within one
    TTL window, so amortizing the read across a query's decisions — and across a session's
    back-to-back queries — costs nothing in accuracy: a stale reading is an older, smaller
    figure, which makes admission slightly conservative and can never over-admit.

    Returns:
        Available bytes, capped to this container's cgroup headroom.
    """
    global _available_cache
    now = time.monotonic()
    cached = _available_cache
    if cached is not None and now < cached[0]:
        return cached[1]
    value = read_available_bytes()
    _available_cache = (now + SAMPLE_TTL_SECONDS, value)
    return value


def read_available_bytes() -> int:
    """One live, uncached reading of available RAM, capped to the cgroup headroom.

    `psutil` when present, else Linux `/proc/meminfo`, else a large sentinel meaning
    "assume headroom" so a platform that reports nothing does not read as full.

    Returns:
        Available bytes for this process.
    """
    try:
        import psutil

        host = int(psutil.virtual_memory().available)
    except ImportError:
        proc = proc_meminfo_available()
        host = proc if proc is not None else (1 << 62)
    return cap_to_cgroup_headroom(host)
