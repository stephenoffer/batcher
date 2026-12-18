"""What the box was, and whether it was fit to measure on.

Every trap recorded in ``BENCHMARK_RESULTS.md`` that produced a *wrong number* rather than
a failed run came from the environment rather than the query: a debug build timed against
release competitors (~8-60x), a box at load 25 on 15 cores that made DuckDB "scale"
backwards from 1 to 8 threads, and ratios quoted across four different machines as if they
were one series. None of those is visible in a table of milliseconds.

So this module does two things and they are deliberately separate:

- **Refuse**: `require_release_build` and `require_quiet_box` stop a run that cannot
  produce a measurement. Both are hard stops rather than warnings, because a warning
  printed above a table of numbers is a warning that gets copied into a document without
  it.
- **Record**: `machine_fingerprint` is what every result document must carry, so a number
  can never be compared against one from a different box without that being obvious.

`require_release_build` moved here from ``run.py`` when the concurrency and resilience
harnesses needed the same gate; it is the same check, unchanged.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys

__all__ = [
    "QUIET_LOAD_PER_CORE",
    "environment_digest",
    "load_per_core",
    "machine_fingerprint",
    "package_versions",
    "require_quiet_box",
    "require_release_build",
]


#: Load-per-core above which a timing is not a measurement. One runnable task per core is
#: exact saturation, so 0.4 leaves the box comfortably idle while tolerating the couple of
#: background threads any Python process carries. The number that motivated a threshold at
#: all was 25 on 15 cores (`BENCHMARK_RESULTS.md`), roughly 1.7 — this is far below it, and
#: deliberately so: the concurrency harness saturates the box *by design*, so a neighbour
#: that would be merely annoying elsewhere silently decides the answer here.
QUIET_LOAD_PER_CORE = 0.4


def load_per_core() -> float | None:
    """The 1-minute run-queue length per available core, or None where unmeasurable.

    Delegates to the engine's own contention probe, which is cgroup-aware — the core count
    that matters is the one the cgroup grants, not the one the kernel advertises. A 96-core
    host under a 15-core quota reads as idle by the naive division and as saturated by this
    one.

    Returns:
        Load per available core, or None on a platform that cannot report it.
    """
    from batcher._internal.hardware import cpu_contention

    return cpu_contention().get("load_per_core")


def require_release_build(*, allow_debug: bool = False) -> None:
    """Refuse to let a debug-build timing pass for a measurement.

    ``just build`` (``maturin develop``) builds the engine with the *dev* profile: no
    ``opt-level``, ``debug_assertions`` on, and every third-party crate unoptimized with
    it. Every comparator here is an installed release wheel, so timing a dev build against
    them measures the profile rather than the engine.

    This used to be a *timing heuristic* — sum 4M integers and warn if it took over 60 ms.
    That guard silently passed on a real dev-build benchmark run: the sum came in under the
    threshold, the suite printed a clean table, and the ratios in it were meaningless. A
    heuristic cannot see a build profile; the engine can, so it now reports one
    (``_native.__engine_profile__``) and this reads it.

    A dev build is a hard stop rather than a warning. A warning above a table of numbers is
    a warning that gets copied into a document without its warning.

    ``BENCH_ALLOW_DEBUG_BUILD=1`` is the same escape as `allow_debug`, for the many
    standalone benchmarks that have no argument parser to hang a flag on. Both exist because
    a guard nobody can override is a guard somebody deletes the first time it is in the way,
    and a deleted guard protects nothing — whereas an override leaves a trace in the command
    that was run.

    Args:
        allow_debug: Skip the check, for deliberately timing a debug build.

    Raises:
        SystemExit: If the installed engine is not a release build.
    """
    if allow_debug or os.environ.get("BENCH_ALLOW_DEBUG_BUILD") == "1":
        return
    from batcher._internal.native import engine

    profile = getattr(engine(), "__engine_profile__", None)
    if profile == "release":
        return
    if profile is None:
        # An engine too old to report its profile. Say so rather than assume either way.
        print(
            "WARNING: this engine does not report its build profile; if it was built with"
            " `just build` the timings below are not measurements.\n"
        )
        return
    raise SystemExit(
        "\n"
        + "!" * 78
        + f"\nThe installed engine is a {profile.upper()} build, so any timing here would"
        "\ncompare an unoptimized Batcher against release competitors.\n"
        "\nRebuild first:   just build-release\n"
        "\nTo time a debug build deliberately, pass --allow-debug-build.\n" + "!" * 78
    )


def require_quiet_box(*, threshold: float = QUIET_LOAD_PER_CORE, allow_busy: bool = False) -> None:
    """Refuse to time anything on a box someone else is already using.

    On a contended box the numbers do not merely get worse, they stop meaning anything:
    at load 25 on 15 cores DuckDB measured *slower* at 8 threads (13.42 s) than at 1
    (6.94 s), which is not a fact about DuckDB. Several deltas in ``BENCHMARK_RESULTS.md``
    are explicitly disavowed for exactly this.

    ``BENCH_ALLOW_BUSY_BOX=1`` is the same escape as `allow_busy`, for the many standalone
    benchmarks with no argument parser to hang a flag on — see the note on
    `require_release_build` for why an overridable guard outlives an absolute one.

    Args:
        threshold: Maximum tolerated load per core.
        allow_busy: Warn instead of exiting, for a run whose purpose is the contention.

    Raises:
        SystemExit: If the box is busier than `threshold` and `allow_busy` is False.
    """
    allow_busy = allow_busy or os.environ.get("BENCH_ALLOW_BUSY_BOX") == "1"
    load = load_per_core()
    if load is None or load <= threshold:
        return
    message = (
        f"load average is {load:.2f} per core (threshold {threshold:.2f}). Another process "
        "is using this machine, so any timing here measures the neighbour."
    )
    if allow_busy:
        print(f"WARNING: {message}\n")
        return
    raise SystemExit(
        "\n" + "!" * 78 + f"\n{message}\n"
        "\nWait for the box to go idle, or pass --allow-busy-box to record a number that\n"
        "is explicitly not comparable to any other run.\n" + "!" * 78
    )


def source_identity(root: str | None = None) -> dict[str, str | None]:
    """The code a run ran: its commit, and a digest of any uncommitted changes on top of it.

    A short SHA marked ``-dirty`` says that changes existed, not which, so two runs of
    different uncommitted code read as the same code. ``dirty_digest`` is a SHA-256 over every
    modified, deleted and untracked (non-ignored) file and its content, ``None`` when the tree
    is clean. A cluster job runs a staged copy with no ``.git``, which used to record the
    commit as ``unknown``; ``submit.py`` now computes both here and passes them as
    ``BT_SOURCE_SHA`` and ``BT_SOURCE_DIRTY_DIGEST``. `root` is the repository to read,
    this one by default.
    """
    if os.environ.get("BT_SOURCE_SHA"):
        digest = os.environ.get("BT_SOURCE_DIRTY_DIGEST") or None
        return {"sha": os.environ["BT_SOURCE_SHA"], "dirty_digest": digest}
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        sha = _git(root, "rev-parse", "HEAD").strip()
        status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    except (OSError, subprocess.SubprocessError):
        return {"sha": "unknown", "dirty_digest": None}
    paths: set[str] = set()
    fields = iter(status.split("\0"))
    for entry in fields:
        if entry:
            paths.add(entry[3:])
            if entry[0] in "RC":  # a rename or copy names its source path next
                paths.add(next(fields))
    files = sorted(p for p in paths if not os.path.isdir(os.path.join(root, p)))
    if not files:
        return {"sha": sha, "dirty_digest": None}
    digest = hashlib.sha256()
    for rel in files:
        full = os.path.join(root, rel)
        if os.path.isfile(full):
            with open(full, "rb") as fh:
                content = hashlib.sha256(fh.read()).hexdigest()
        else:
            content = "deleted"
        digest.update(f"{rel}\0{content}\n".encode())
    return {"sha": sha, "dirty_digest": digest.hexdigest()}


def _git(root: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", root, *args], capture_output=True, text=True, timeout=10, check=True
    ).stdout


def short_source(source: dict[str, str | None]) -> str:
    """`source` as the short form a header prints: ``abc12345``, or ``abc12345-dirty``."""
    return str(source["sha"])[:8] + ("-dirty" if source["dirty_digest"] else "")


def _cpu_model() -> str:
    """The CPU's marketing name from ``/proc/cpuinfo``, or the platform's processor string."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


#: The engines and libraries a comparison's numbers depend on. Recorded at their exact
#: installed version: `pyproject.toml` states lower bounds, so two runs of one commit can
#: time different competitors without anything in the result saying so.
_COMPARED_PACKAGES = ("duckdb", "polars", "pyarrow", "numpy", "daft", "pyspark", "ray", "pandas")


def package_versions() -> dict[str, str | None]:
    """The exact installed version of every compared engine, ``None`` where absent."""
    out: dict[str, str | None] = {}
    for name in _COMPARED_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment_digest() -> str:
    """A SHA-256 over every installed distribution's ``name==version``, sorted.

    Two runs with the same digest ran against the same transitive dependency set; two with
    different digests did not, whatever their direct versions say. It is a fingerprint, not
    a lockfile: it detects drift, it does not reproduce the environment.
    """
    pins = sorted(
        f"{(d.metadata['Name'] or '').lower()}=={d.version}"
        for d in importlib.metadata.distributions()
    )
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()


def machine_fingerprint() -> dict[str, object]:
    """Everything needed to know whether two numbers are comparable.

    This is the first record of every result document the benchmark harnesses write. The
    reason it exists is that ``BENCHMARK_RESULTS.md`` accumulated numbers from at least
    four machines — a 16-core box under a 15-core cgroup quota, a 92-core box, a 96-core
    box, and an 8-node cluster — and ratios move by an order of magnitude between them.
    Without the fingerprint attached, two rows of the same table are not a comparison.

    Both core counts are recorded on purpose: `cpu_count_available` is what the cgroup
    grants and what the engine will actually use, `cpu_count_logical` is what the kernel
    advertises. When they differ, that difference is usually the whole story.

    Returns:
        A JSON-serializable mapping of host, CPU, memory, kernel, engine, and git facts.
    """
    from batcher._internal.hardware import available_cpu_count, machine_memory_bytes
    from batcher.api.session.versions import versions

    vers = versions()
    source = source_identity()
    return {
        "host": platform.node(),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count() or 0,
        "cpu_count_available": available_cpu_count(),
        "memory_bytes": machine_memory_bytes(),
        "kernel": platform.platform(),
        "python": vers["python"],
        "batcher": vers["batcher"],
        "engine": vers["engine"],
        "engine_profile": vers["engine_profile"],
        "git_sha": short_source(source),
        "source": source,
        "packages": package_versions(),
        "environment_sha256": environment_digest(),
        "load_per_core_at_start": load_per_core(),
        "argv": sys.argv[1:],
    }
