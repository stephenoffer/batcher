"""Worker-side scan read primitives — how a distributed worker reads its split slice.

Split out of `partition_io` (which owns *partitioning* — assigning splits to workers)
because *reading* them is a distinct, throughput-critical concern. The dominant cost of a
distributed scan is object-store read throughput, so the reader is chosen for speed:

* `_read_split_batches` — the entry point. For uniform Parquet row-group splits it runs the
  **native Rust reader** (`bc-io`), which groups the splits by file and reads those files'
  row-groups concurrently, fetching each one's projected column chunks concurrently in turn.
  Failing that (an unsupported scheme, a read error, `BATCHER_NATIVE_READER=0`) it falls back
  to an async, coalesced **pyarrow dataset scan** (every assigned row-group read concurrently
  in C++ with column-chunk coalescing + readahead), and failing *that* to a bounded
  thread-pool prefetch over per-split reads. All three stream and preserve file order, so
  which one runs is a throughput decision and never a correctness one.

`_SCAN_PREFETCH` / `_SPLIT_TARGET_BYTES` are read tuning the partitioner also consults, so
they live here as the single source of truth.
"""

from __future__ import annotations

import collections
import contextvars
import functools
import os
import threading
from inspect import signature

from batcher._internal.hardware.memory import machine_memory_bytes
from batcher._internal.logging import note_suppressed
from batcher.config import active_config
from batcher.config.env import env_float, env_int
from batcher.io.filesystem import get_file_cache, resolve_filesystem
from batcher.io.source.readahead import native_read_depth, projected_rg_bytes
from batcher.io.source.readahead import ordered_concurrent as _ordered_concurrent
from batcher.io.splits import Split
from batcher.io.stats.file_identity import files_version
from batcher.plan.types import retained_bytes

# Splits a worker reads ahead concurrently while folding the current one. A distributed
# scan is I/O-LATENCY-bound on object storage (a single connection is far below a node's
# bandwidth, and each request waits ~tens of ms), so the number of in-flight reads — not
# bandwidth — caps throughput. Reading ahead overlaps I/O with compute and keeps many
# connections busy at once: on TPC-H sf100 raising this 8 → 32 cut the distributed agg
# ~53s → ~31s (it plateaus past 32). Bounded: peak memory is ≤ `depth` in-flight splits.
# Module-level (not `config`) so it applies on a worker without shipping the driver's
# config_context; env-overridable for wider tables / tighter RAM.
_SCAN_PREFETCH = env_int("BATCHER_SCAN_PREFETCH", 32, floor=1)

# Target compressed bytes per scan split — coalesces a source's native chunks. Parquet
# files with many small row-groups (sf100 lineitem: 49/file → 4,900 one-row-group splits)
# make per-request latency the bottleneck; packing adjacent row-groups to this size turns
# hundreds of tiny GETs per worker into a few dozen large reads. `_scan_splits` applies it
# only while enough splits remain to keep the fan-out busy. Env-overridable.
_SPLIT_TARGET_BYTES = env_int("BATCHER_SPLIT_TARGET_BYTES", 64 << 20, floor=1 << 20)

# Object-store read concurrency for the dataset scan. The scan is S3-LATENCY-bound, so
# throughput tracks the number of in-flight range requests, which pyarrow caps at the
# global IO thread pool — whose default of 8 throttles a 16-core worker to ~120 MB/s.
# Raising it to 32 measured ~6x on a TPC-H sf100 worker (121 → 716 MB/s); it plateaus past
# ~32 threads. The pool itself is lifted by `io.filesystem.ensure_io_threads` (shared with
# the single-node read path); `fragment_readahead` is how many files a worker reads at once,
# `batch_readahead` how far it reads into each. All env-overridable.
_FRAGMENT_READAHEAD = env_int("BATCHER_FRAGMENT_READAHEAD", 32, floor=2)
_BATCH_READAHEAD = env_int("BATCHER_BATCH_READAHEAD", 64, floor=2)


# Native Rust parquet reader (bc-io via bc_py): decodes parquet over object_store
# (S3/GCS/Azure/HTTP/local), fetching the projected row-groups concurrently.
#
# This was OPT-IN, on a recorded measurement that it "trails pyarrow's AWS C++ SDK (~3x on
# the cluster) under concurrent distributed load". That deficit was real and its cause was
# **this module**, not object_store's HTTP client: `_native_scan_batches` read its per-file
# windows one after another, so a partition spread over ten files paid ten object-store
# round trips in series. With those windows read concurrently (`_ordered_concurrent`) the
# same reader is the fastest of the four on a cold partition read, and end to end on the
# 65 x 16-core fleet, TPC-H sf100, scan cache off, best of 3, sums identical:
#
#     scan + sum          pyarrow 1,076 ms -> native 580 ms   (1.86x)
#     scan + heavy UDF    pyarrow 3,086 ms -> native 2,168 ms  (1.42x)
#
# So it is now the default. The previous default was set on a measurement of the same kind,
# which is the reason to keep this reversible rather than to trust the new one more:
# `BATCHER_NATIVE_READER=0` restores the pyarrow dataset scan (well-tuned: 32 IO threads +
# readahead), and that is the first thing to try if a distributed read regresses.
_NATIVE_READER = os.environ.get("BATCHER_NATIVE_READER", "1") not in ("0", "false", "")

# Row-groups per native read call. The native reader returns a *materialized* batch list,
# so reading a whole file at once would buffer the worker's entire partition — defeating
# the streaming partial-aggregate's bounded memory (and its read/compute overlap). Reading
# in windows of this many row-groups bounds the in-flight memory to ~one window while
# still fetching that window's row-groups concurrently. Env-overridable.
_NATIVE_RG_WINDOW = env_int("BATCHER_NATIVE_RG_WINDOW", 8, floor=1)


# --- Worker scan cache: decoded batches kept on the persistent worker between queries ---
# Distributed scans are object-store-read-bound; caching the decoded Arrow batches on the
# (session-fleet) worker lets a warm/repeated query skip both the S3 fetch and the decode
# and run at compute speed. Bounded LRU by total cached bytes — defaults to a fraction of
# the node's RAM so it never crowds out the working set; `BATCHER_SCAN_CACHE_BYTES=0`
# disables it. Lives on the worker process, so it persists exactly as long as the fleet.
@functools.lru_cache(maxsize=1)
def _scan_cache_siblings() -> int:
    """How many worker processes share this node's RAM with us — never below 1.

    A Ray node runs about one worker process per CPU, and this cache is a module-level
    constant *per process*. Sizing it against the node's whole RAM therefore promises each
    of them the same bytes: on a 16-CPU / 32 GB worker the node-level budget came to
    ~154 GB. The cap has to be this process's *share*, not the machine.
    """
    try:
        import ray

        if ray.is_initialized():
            # The node's own CPU count, not the cluster's — the RAM being divided is local.
            node_id = ray.get_runtime_context().get_node_id()
            for node in ray.nodes():
                if node.get("NodeID") == node_id:
                    cpus = int(node.get("Resources", {}).get("CPU", 0))
                    if cpus > 0:
                        return cpus
    except Exception as exc:
        note_suppressed("dist", "read local node CPU count", exc)
    # The cgroup/affinity-aware count, not `os.cpu_count()`'s host total. A worker container
    # limited to 4 of a host's 64 cores runs ~4 sibling processes, not 64, so dividing the RAM
    # budget by the host count shrinks each process's cache ~16x below its real share.
    from batcher._internal.hardware import available_cpu_count

    return max(1, available_cpu_count())


def _default_scan_cache_cap() -> int:
    frac = env_float("BATCHER_SCAN_CACHE_FRACTION", 0.3, floor=0.0)
    # `machine_memory_bytes` rather than `psutil.virtual_memory().total`, which reports the
    # **host's** RAM. Under a container -- the ordinary way a Ray worker runs -- the cgroup
    # cap is the real ceiling, and a 4 GiB container on a 512 GiB node sized this cache
    # against 512 GiB and got the cgroup to OOM-kill it. That is precisely the failure the
    # comment below worries about, arriving through the number rather than the divisor, and
    # `machine_memory_bytes` is documented as "the one implementation" every memory-sizing
    # decision reads: it takes the tightest of host RAM, `memory.max`, `memory.high`, the
    # batch scheduler's grant and `RLIMIT_AS`.
    #
    # The fallback is the configured default, not a hardcoded 8 GiB. Same spelling
    # `carbonite.memory.probe` uses, so an operator who tells Batcher how much memory it has
    # is believed here too instead of being overridden by a constant.
    total = machine_memory_bytes() or active_config().memory.default_total_bytes
    # `total` is the *node's* RAM but this cap is enforced per process, so divide it by the
    # processes sharing the node. Without this the bound is real per process and meaningless
    # per node — every worker independently fills to `frac * node_RAM` and the node OOMs.
    return int(total * frac / _scan_cache_siblings())


@functools.lru_cache(maxsize=1)
def _scan_cache_cap() -> int:
    """The per-process scan-cache ceiling, resolved on first use rather than on import.

    Computed lazily for one reason: `_scan_cache_siblings` asks Ray how many CPUs this node
    has, and doing that at module scope meant *importing Ray* — 0.44 s and a heavyweight
    dependency — inside every purely local query, which reaches this module through the
    partition planner and never touches a cluster.
    `tests/unit/test_cold_start_imports.py` exists to catch exactly that, and a module-level
    constant is how it comes back: the import moves from a call site someone would notice to
    one nobody reads.

    Memoized, so the answer is still computed once per process and every reader after the
    first pays a dictionary lookup.

    Returns:
        The cache ceiling in bytes, from `BATCHER_SCAN_CACHE_BYTES` when set.
    """
    override = os.environ.get("BATCHER_SCAN_CACHE_BYTES")
    return int(override) if override else _default_scan_cache_cap()


_SCAN_CACHE: collections.OrderedDict = collections.OrderedDict()  # key -> (bytes, [batches])
_SCAN_CACHE_BYTES = 0
_SCAN_CACHE_LOCK = threading.Lock()


# --- Broken-record tolerance (distributed.on_read_error="skip") --------------------
# Count of splits (file / row-group group) a worker skipped because they failed to read.
# Process-wide on the worker, read by `skipped_splits()` and drained by
# `drain_skipped_splits()`; it is not shipped to the driver. A skip is a data loss, so each
# one also logs a warning, which is the record the driver sees.
_SKIPPED_SPLITS = 0
_SKIPPED_LOCK = threading.Lock()


def skipped_splits() -> int:
    """Cumulative count of splits this worker skipped under ``on_read_error="skip"``.

    Non-zero means the scan dropped unreadable data (a corrupt file / row-group) rather
    than failing. It is a worker-process total, so on a persistent fleet worker it answers
    "how much has this process ever skipped", not "how much did my query skip" — use
    `drain_skipped_splits` for the per-query figure.
    """
    return _SKIPPED_SPLITS


def drain_skipped_splits() -> int:
    """Return this worker's skip count and reset it to zero — the per-query reading.

    A fleet worker outlives the query that ran on it, so a cumulative counter cannot answer
    "did MY job lose data", the only question that matters when a petabyte-scale scan
    quietly drops a corrupt shard. Draining gives a per-query figure on the worker.

    The count stays on the worker: no task returns it and the driver sums nothing. The
    driver-visible record of a skip is the warning `_record_skipped` logs per split, which
    Ray forwards from the worker's log.
    """
    global _SKIPPED_SPLITS
    with _SKIPPED_LOCK:
        total, _SKIPPED_SPLITS = _SKIPPED_SPLITS, 0
    return total


def _record_skipped(split, exc: Exception) -> None:
    """Count and log a split skipped under ``on_read_error="skip"``."""
    global _SKIPPED_SPLITS
    with _SKIPPED_LOCK:
        _SKIPPED_SPLITS += 1
    try:
        from batcher._internal.logging import get_logger

        ident = getattr(split, "path", None) or getattr(split, "identity", lambda: split)()
        get_logger("dist.scan").warning("skipping unreadable split %s: %s", ident, exc)
    except Exception:  # pragma: no cover - logging must never break the scan
        # Deliberately the one handler that stays silent: this *is* the logging path, so
        # anything it could report would take the same route that just failed.
        pass


def _scannable_fragments(splits):
    """``[(path, row_groups | None)]`` when the coalesced dataset scan can read `splits`.

    Two split kinds qualify, and admitting the second is what lets a small-file corpus be
    planned cheaply *and* read quickly:

    - `RowGroupSplit` — the driver read the footer, so the exact row-groups are known.
    - A **whole-file** Parquet split (`FileSplit`/`MultiFileSplit`) — the row-groups are not
      known, and do not need to be: a fragment built without them covers the file, and the
      worker reads that footer itself, concurrently with every other fragment's.

    That second case is the point. Sub-file splits read faster here (the scanner coalesces
    column-chunk ranges and reads fragments ahead in C++, and the result is cacheable), but
    knowing where the row-groups are costs the *driver* one footer read per file before any
    worker starts — 18.3 s over 8,192 files, serial with the whole cluster idle. If
    whole-file splits fell out of this fast path onto the per-split reader, avoiding that
    sweep would mean giving up the reader too: a 24 GB corpus measured 5.5 s read + 18.3 s
    plan against 9.3 s read + 0.07 s plan. Accepting them here removes the choice: the
    footer work moves off the driver and onto the workers that open the files anyway.

    Returns None — caller falls back — for any other split kind, and for a Parquet split
    carrying reader kwargs. Those kwargs are a bring-your-own filesystem, `storage_options`,
    or an `on_error` policy (`FileSource._reader_kwargs`), none of which this scanner
    applies: it resolves the backend itself and reads fail-fast. This is the same condition
    on which `ParquetSource._file_splits` declines its own row-group fast path, for the same
    reason — a split whose credentials or tolerance would be silently dropped must be read
    by the reader that honors them.
    """
    from batcher.io.splits import ConformedSplit, FileSplit, MultiFileSplit, RowGroupSplit

    frags: list[tuple[str, list[int] | None]] = []
    for split in splits:
        # Taken only once each footer matches its strict-mode contract (`fragments_conform`).
        if isinstance(split, ConformedSplit):
            split = split.inner
        if isinstance(split, RowGroupSplit):
            frags.append((split.path, list(split.row_groups)))
            continue
        if not isinstance(split, FileSplit | MultiFileSplit):
            return None
        if split.format_name != "parquet" or split.kwargs:
            return None
        paths = (split.path,) if isinstance(split, FileSplit) else split.paths
        frags.extend((p, None) for p in paths)
    return frags or None


def planned_version(splits) -> str | None:
    """The version of every file `splits` reads, as the process planning the read sees it.

    The worker's scan cache keys on this, so it is computed where the splits are planned
    and shipped with them, never re-derived on the worker. A worker's own stat can be
    stale: an NFS client caches a file's attributes for seconds, so a node that did not
    write a just-overwritten file still reports its old size and mtime. On an 8-node NFSv4
    cluster every other node did, in every round, and its key matched the old entry.
    Opening the file would revalidate it, but costs a round trip per file on the warm path
    the cache exists for: 2,000 files measured 12.6 ms by stat and 2,180 ms by open.

    The planner's view is also the one the splits describe, since their row-groups come
    from the footer it read. What this cannot see is a write by *another* node inside the
    attribute-cache window, which the planner's own listing and footer cache miss as well.

    Returns:
        A hex digest, or None when the splits are not cacheable or a file cannot be
        identified; the worker then reads uncached.
    """
    paths = sorted({path for path, _ in _scannable_fragments(splits) or ()})
    return files_version(paths, resolve_filesystem(paths[0])) if paths else None


def _scan_cache_key(splits, projection, predicate, version: str) -> tuple:
    """A stable key for a partition's decoded batches: which row-groups, which columns,
    which pushed predicate, and which version of each file.

    `identity()` encodes file + row-groups; the projection and predicate are part of the
    result, so they must be part of the key. So is the version: `FileSink` writes
    deterministic names, so an overwrite reuses every path, and a key without it served a
    rewritten file's previous rows from any worker that had read the old one. It is the
    driver's `planned_version`, not this worker's stat, for the reason that function gives."""
    ids = tuple(sorted(s.identity() for s in splits))
    proj = tuple(projection) if projection is not None else ()
    return (ids, version, proj, repr(predicate))


_SCAN_CACHE_HITS = 0
_SCAN_CACHE_MISSES = 0


def _scan_cache_get(key):
    global _SCAN_CACHE_HITS, _SCAN_CACHE_MISSES
    with _SCAN_CACHE_LOCK:
        hit = _SCAN_CACHE.get(key)
        if hit is None:
            _SCAN_CACHE_MISSES += 1
            return None
        _SCAN_CACHE.move_to_end(key)  # LRU: mark most-recently-used
        _SCAN_CACHE_HITS += 1
        return hit[1]


def scan_cache_stats() -> dict[str, int | float]:
    """This worker's decoded-batch scan-cache effectiveness (hits, misses, hit-rate, bytes).

    A high hit-rate on a persistent fleet worker means repeated reads of the same
    split+projection are served at compute speed (no S3, no decode) — the warm-path win that
    is invisible without these counters. Hit-rate is `0.0` before any lookup."""
    with _SCAN_CACHE_LOCK:
        total = _SCAN_CACHE_HITS + _SCAN_CACHE_MISSES
        return {
            "hits": _SCAN_CACHE_HITS,
            "misses": _SCAN_CACHE_MISSES,
            "hit_rate": (_SCAN_CACHE_HITS / total) if total else 0.0,
            "used_bytes": _SCAN_CACHE_BYTES,
        }


def _scan_cache_put(key, batches, nbytes) -> None:
    global _SCAN_CACHE_BYTES
    if nbytes > _scan_cache_cap():
        return
    with _SCAN_CACHE_LOCK:
        if key in _SCAN_CACHE:
            return
        _SCAN_CACHE[key] = (nbytes, batches)
        _SCAN_CACHE_BYTES += nbytes
        while _scan_cache_cap() < _SCAN_CACHE_BYTES and _SCAN_CACHE:
            _evk, (evb, _ev) = _SCAN_CACHE.popitem(last=False)  # evict least-recently-used
            _SCAN_CACHE_BYTES -= evb


def _read_split_batches(splits, projection, predicate, on_read_error="error", version=None):
    """Stream `splits`' decoded batches, serving from the worker's scan cache when warm.

    On a persistent (session-fleet) worker, the SAME splits route here on every query
    (the split→worker assignment is deterministic), so the first read decodes from object
    storage and caches the result and later reads of the same data + projection +
    predicate skip S3 and decode entirely — the warm path runs at compute speed, where
    Batcher beats the read-bound competition. A Parquet file is *not* immutable under its
    name (an overwrite reuses `part-00000.parquet`), so the key carries `version`, the
    `planned_version` the caller's planner computed, and a rewrite misses. Falls through to
    a normal (uncached) read when caching is off, the splits aren't cacheable row-groups,
    no `version` was given, or the partition exceeds the cache budget (then it just streams).
    A caller that forgets the version therefore reads slower, never stale.

    Under ``on_read_error="skip"`` the read bypasses the cache and the coalesced bulk
    scans for the per-split reader, so an unreadable split is skipped in isolation without
    poisoning a cache entry (see `_read_split_batches_uncached`)."""
    if (
        on_read_error == "skip"
        or version is None
        or not (_scan_cache_cap() > 0 and splits and _scannable_fragments(splits) is not None)
    ):
        yield from _read_split_batches_uncached(splits, projection, predicate, on_read_error)
        return
    key = _scan_cache_key(splits, projection, predicate, version)
    cached = _scan_cache_get(key)
    if cached is not None:
        yield from cached
        return
    # Miss: stream the fresh read while accumulating it for the cache. If the partition
    # outgrows the budget, stop accumulating and just stream (never balloon memory).
    # Charged what each batch *retains*: a reader that hands back a window of a larger
    # buffer holds the whole buffer, and this cap is on memory held, not rows addressed.
    acc: list | None = []
    acc_bytes = 0
    for batch in _read_split_batches_uncached(splits, projection, predicate):
        yield batch
        if acc is not None:
            acc.append(batch)
            acc_bytes += retained_bytes(batch)
            if acc_bytes > _scan_cache_cap():
                acc = None  # too large to cache; keep streaming
    if acc is not None:
        _scan_cache_put(key, acc, acc_bytes)


def _read_split_batches_uncached(splits, projection, predicate, on_read_error="error"):
    """The reader itself (no cache): native Rust for predicate-free row-group splits, else
    the coalesced pyarrow dataset scan, else the prefetch pool. All stream and push
    projection, so the result is identical and a worker never holds its whole partition.

    ``on_read_error="skip"`` uses the per-split prefetch reader (not the coalesced bulk
    scans) so a failing split is skipped in isolation — the bulk scan reads many
    row-groups concurrently in C++ and a mid-stream decode error can't be attributed to
    one split, so it can't skip just the bad one."""
    if on_read_error == "skip":
        yield from _prefetch_split_reads(
            splits, projection, predicate, _SCAN_PREFETCH, skip_errors=True
        )
        return
    if _NATIVE_READER:
        native = _native_scan_batches(splits, projection, predicate)
        if native is not None:
            yield from native
            return
    scan = _dataset_scan_batches(splits, projection, predicate)
    if scan is not None:
        yield from scan
    else:
        yield from _prefetch_split_reads(splits, projection, predicate, _SCAN_PREFETCH)


def _native_read_depth(units: list[tuple[str, list[int]]], splits=(), cols=None) -> int:
    """Native row-group windows to keep in flight, budgeted in projected bytes.

    `io.source.read_budget.native_read_depth` over `splits`' projected row-group size (`cols`
    the projection) and this node's process count, falling back to `_SCAN_PREFETCH` row
    groups when the row groups are unsized.
    """
    rg_bytes = projected_rg_bytes(list(splits), cols)
    return native_read_depth(units, rg_bytes, _SCAN_PREFETCH, _scan_cache_siblings())


def _native_scan_batches(splits, projection, predicate=None):
    """Read uniform Parquet row-group splits with the native Rust reader, or `None`.

    Groups the splits by file, cuts each file's requested row-groups into windows, and reads
    those windows concurrently in file order (`_ordered_concurrent`) — each native call
    fetching its own window's column chunks concurrently in turn. A pushed `predicate` is
    applied as native row-group pruning — its zone-map-provably-empty groups are never
    fetched or decoded;
    the pruning is superset-safe (the engine keeps the `Filter` operator downstream, so a
    non-pushable predicate just reads more rows). Returns `None` (caller falls back to
    pyarrow) when the splits aren't all `RowGroupSplit`s or the native extension/read is
    unavailable — so an unsupported scheme or any read error never fails the scan.
    """
    from batcher.io.formats.structured import _parquet_native
    from batcher.io.splits import RowGroupSplit

    if not splits or not all(isinstance(s, RowGroupSplit) for s in splits):
        return None
    try:
        from batcher.config import active_config

        batch_rows = active_config().execution.morsel_rows
    except Exception:
        return None
    # Preserve file order; union each file's requested row-groups.
    by_file: dict[str, list[int]] = {}
    for s in splits:
        by_file.setdefault(s.path, []).extend(s.row_groups)
    cols = list(projection) if projection is not None else None
    # A row count is not a memory bound. `morsel_rows` of a 147 KB decoded image is 2.4 GB of
    # decoder working set per read, which is what OOM-killed a GPU inference actor holding a
    # node's worth of them; the byte cap is a no-op for an ordinary row. See
    # `_parquet_native.NATIVE_READ_TARGET_BYTES`.
    try:
        batch_rows = _parquet_native.native_read_batch(splits[0].schema(), cols, ceiling=batch_rows)
    except Exception as exc:
        note_suppressed("dist", "native parquet read batch sizing", exc)

    # Window the row-groups so the worker reads ~one window at a time (bounded memory +
    # read/compute overlap) instead of materializing its whole partition.
    units: list[tuple[str, list[int]]] = []
    for path, rgs in by_file.items():
        ordered = sorted(set(rgs))
        for i in range(0, len(ordered), _NATIVE_RG_WINDOW):
            units.append((path, ordered[i : i + _NATIVE_RG_WINDOW]))
    uris: dict[str, str] = {}

    def _read_window(unit: tuple[str, list[int]]):
        path, window = unit
        if path not in uris:  # here, not up front: with a disk cache on, this downloads the file
            uris[path] = _local_copy(path, len(set(by_file[path]))) or _native_uri(path)
        return _parquet_native.read_row_groups_filtered(
            uris[path], window, cols, predicate, batch_rows
        )

    def _gen():
        """The windows, read CONCURRENTLY and yielded in file order.

        Each native call already fetches its own window's column chunks concurrently, but
        run one after another the calls would make a partition spread over many files pay a
        full object-store round trip per file, in series, with the task's reserved cores
        idle throughout. That is the common shape, not a corner: the
        partitioner balances a source's splits across tasks, so a task's ten splits are
        typically ten *different* files.

        Measured inside a real Ray task on the 65-node fleet, one TPC-H sf100 `lineitem`
        partition (10 splits / 10 files / 10 MB projected), median of 6 partitions per
        reader, each partition read exactly once by exactly one reader: serial 1.403 s,
        concurrent 0.474 s (2.96x), against PyArrow's coalesced dataset scan at 0.787 s and
        its concurrent per-split reader at 0.785 s. This reader went from the slowest of
        the four to the fastest, on serialization alone.

        Measure it that way or not at all: reading the SAME partition with each reader in
        turn reports ~9x rather than ~3x, because whichever reader goes first pays the
        connection setup the rest inherit.

        The win is on a COLD read. `_read_split_batches` caches decoded batches on the
        worker, so a repeated query re-reads nothing and this path is off its critical path
        entirely — which is why a warm best-of-N benchmark moves far less. See
        `benchmarks/BENCHMARK_RESULTS.md` for the cold/warm split.
        """
        # Under the caller's config, which a pool thread starts without: it names the disk cache.
        context = contextvars.copy_context()
        reads = _ordered_concurrent(
            units,
            lambda unit: context.copy().run(_read_window, unit),
            _native_read_depth(units, splits, cols),
        )
        for i, ((path, window), batches) in enumerate(zip(units, reads, strict=True)):
            if batches is None:
                if i == 0:  # nothing delivered yet, so the whole scan can go to pyarrow
                    raise _NativeUnavailable
                # Earlier windows are already downstream, so only this one is read again. If
                # pyarrow fails too, its error says why, and is classified for a task retry.
                batches = RowGroupSplit(path, tuple(window)).read(cols, predicate)
            yield from batches

    # Probe the first read eagerly so a failure falls back to pyarrow instead of yielding
    # a half-stream; on success, chain the probed batches back in.
    gen = _gen()
    try:
        first = next(gen, _SENTINEL)
    except Exception as exc:
        note_suppressed("dist", "native parquet read", exc)
        return None
    if first is _SENTINEL:
        return iter(())
    return _chain_first(first, gen)


_SENTINEL = object()


class _NativeUnavailable(Exception):
    """Raised inside the native scan generator when the native read returns no result, so
    the eager first-batch probe falls back to the pyarrow dataset scan."""


def _chain_first(first, rest):
    yield first
    yield from rest


# Resolved S3 bucket → region, cached. Worker nodes often lack AWS_REGION in their env,
# and object_store needs the region to address the bucket; resolve it once per bucket
# (pyarrow's GetBucketLocation) and pass it on the URI so the native reader is region-
# correct without relying on worker environment.
_S3_REGION: dict[str, str] = {}


def _native_uri(path: str) -> str:
    """The URI to hand the native reader, with the S3 region appended for `s3://` paths.

    A no-op for non-S3 schemes / local paths, and when the URI already carries a region.
    """
    if not path.startswith(("s3://", "s3a://")) or "region=" in path:
        return path
    # Skip the AWS-only GetBucketLocation probe when an endpoint override already says
    # where the bucket lives: on-prem S3 (MinIO / Ceph) may not implement that call at all.
    if "endpoint" in path or os.environ.get("AWS_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT"):
        return path
    bucket = path.split("://", 1)[1].split("/", 1)[0]
    region = _S3_REGION.get(bucket)
    if region is None:
        try:
            import pyarrow.fs as pafs

            region = pafs.resolve_s3_region(bucket)
        except Exception:
            region = ""
        _S3_REGION[bucket] = region
    if not region:
        return path
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}region={region}"


def _local_copy(path: str, wanted_groups: int) -> str | None:
    """The disk-cache copy of `path` for the native reader, or None to read it where it is.

    Downloads the file only for a caller reading at least half of its row groups. A large file
    is split over many workers, and each would otherwise fetch all of it to read its own part.
    A copy that is already there is used whoever asks.
    """
    if get_file_cache() is None:
        return None
    from batcher.io.splits.parquet import _parquet_footer

    fetch = 2 * wanted_groups >= _parquet_footer(path).num_row_groups
    return resolve_filesystem(path).cached_copy(path, fetch=fetch)


def _dataset_scan_batches(splits, projection, predicate):
    """A streaming pyarrow dataset scanner over `splits` as Parquet fragments, or `None`
    when `_scannable_fragments` declines them OR the scan can't be built (caller then falls
    back). Reads the worker's fragments concurrently in C++ (`pre_buffer` coalesces the
    projected column-chunk byte ranges; fragment/batch readahead overlap I/O) — no Python
    read loop, no whole-partition materialization.
    Result-invariant: same rows/columns as the per-split read."""
    fragments = _scannable_fragments(splits) if splits else None
    if fragments is None:
        return None
    try:
        import pyarrow.dataset as pads

        from batcher.io.filesystem import ensure_io_threads, resolve_filesystem
        from batcher.io.splits.conformed import fragments_conform

        ensure_io_threads()  # lift the 8-thread S3 read cap (shared with the single-node path)
        fsw = resolve_filesystem(fragments[0][0])
        pafs = getattr(fsw, "_fs", None)
        if pafs is None or fsw.native_read_target(fragments[0][0]) is None:
            return None  # no pyarrow filesystem, or a disk cache only the per-split read uses
        fmt = pads.ParquetFileFormat(
            default_fragment_scan_options=pads.ParquetFragmentScanOptions(pre_buffer=True)
        )
        # `row_groups=None` means the whole file, and is how a whole-file split avoids
        # needing the footer the driver never read — the scanner opens it on the worker.
        frags = [
            fmt.make_fragment(fsw._p(path).rstrip("/"), filesystem=pafs, row_groups=row_groups)
            for path, row_groups in fragments
        ]
        if not fragments_conform(splits, frags, _SCAN_PREFETCH):
            return None  # a file differs from its strict-mode contract; the split conforms it
        dset = pads.FileSystemDataset(frags, frags[0].physical_schema, fmt, pafs)
        expr = None
        if predicate is not None:
            from batcher.io.predicate import to_pyarrow_expression

            # Type each literal to its own column. Without the schema a temporal literal
            # stays whatever the IR carried — a string for `EventDate >= '2013-07-01'` —
            # and arrow has no `date32 >= string` kernel, so the scanner raises
            # `ArrowNotImplementedError` from inside the map task instead of pruning. The
            # same query runs single-node, where the filter is the engine's rather than the
            # scanner's, which is what made it look like a distributed-only failure: it was.
            # (Six ClickBench queries, q36-q39/q41/q42.)
            expr = to_pyarrow_expression(predicate, frags[0].physical_schema)
        return dset.scanner(
            columns=projection,
            filter=expr,
            use_threads=True,
            batch_readahead=_BATCH_READAHEAD,
            fragment_readahead=_FRAGMENT_READAHEAD,
        ).to_batches()
    except Exception:  # any scan-build failure → fall back to the per-split pool
        return None


def _split_read(split: Split, projection: list[str] | None, predicate: dict | None) -> list:
    """Read a split, passing `predicate` only if its `read` accepts one."""
    if predicate is not None and "predicate" in signature(split.read).parameters:
        return split.read(projection, predicate=predicate)
    return split.read(projection)


def _prefetch_split_reads(splits, projection, predicate, depth: int, skip_errors: bool = False):
    """Yield each split's batches **in order**, reading up to `depth` splits ahead on a
    thread pool so object-store I/O overlaps the caller's per-split compute and several
    reads run at once. `depth <= 1` (or a single split) is the plain sequential read.

    Memory is bounded to at most `depth` in-flight split reads — the map-side fold consumes
    each before the window advances, so a wide partition never materializes whole. Read
    order is preserved (a FIFO of futures), so a downstream that assumes file order is
    unaffected.

    `skip_errors` (``on_read_error="skip"``): a split whose read raises is recorded and
    skipped instead of failing the scan, so one corrupt file/row-group never loses its
    healthy siblings. Off by default — a read failure propagates (fail-fast).
    """

    def _on_error(split, exc: Exception) -> bool:
        if not skip_errors:
            return False
        _record_skipped(split, exc)  # a bad split is skipped, not fatal
        return True

    for batches in _ordered_concurrent(
        splits, lambda s: _split_read(s, projection, predicate), depth, _on_error
    ):
        yield from batches
