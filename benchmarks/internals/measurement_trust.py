"""Can the subsystems that adapt to Batcher's hardware measurements believe them?

`cpu_utilization.py` beside this holds one query's CPU counter against `getrusage`. This checks
the places where a true counter still becomes a false belief:

* **Overlap.** The OS counts the process. Several queries at once must report, between them,
  the CPU the process used, and must say their readings are shared.
* **Learning.** What `cpu_shares` and `learned_cpu_weight_factor` read back has to be the
  utilization the run really had, not a figure fixed by the executor that ran it.
* **Memory.** Usage has to come from the cgroup whose limit it is compared with.
* **Self-throttling.** `carbonite.policies.cpu_budget` cuts fan-out when the machine is
  oversubscribed. On a box running nothing else, a run of busy queries must not count as
  somebody else's load. The one-minute load average needs about a minute to show it, which is
  why this step is the long one.

Exits non-zero when a check fails. Run on a quiet Linux box:
    python benchmarks/internals/measurement_trust.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import batcher as bt
from batcher import col, core
from batcher._internal import events
from batcher._internal.hardware import available_cpu_count, cgroup_v2_dirs, cpu_contention
from batcher.carbonite.memory import probe
from batcher.carbonite.policies.cpu_budget import reduced_core_budget
from batcher.config import active_config
from batcher.dist.adaptive_sizing import learned_cpu_weight_factor
from batcher.kyber.cpu_shares import load_cpu_utilization

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envinfo import machine_fingerprint, require_release_build

ROWS = int(os.environ.get("ROWS", "60000000"))
#: Seconds of back-to-back load before the self-throttling verdict is read.
LOAD_SECONDS = float(os.environ.get("LOAD_SECONDS", "75"))
#: How far a reported figure may sit from the process's own before it is a defect. Planning
#: and result handling run outside the engine's window, so a small shortfall is expected.
_TOLERANCE = 0.15

_failures: list[str] = []


def _check(name: str, ok: bool, detail: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        _failures.append(name)


def _group_by(table):
    return table.group_by(k=col("a") % 100_000).agg(s=(col("b") * col("b")).sum())


def _sort(table):
    return table.select(k=col("a") % 1_000_003, v=col("b")).sort("k").limit(10_000_000)


def _cpu_and_wall(work) -> tuple[float, float]:
    cpu, wall = time.process_time(), time.perf_counter()
    work()
    return time.process_time() - cpu, time.perf_counter() - wall


def check_overlap(table, usages: list[dict]) -> None:
    print("\noverlapping queries")
    for n in (1, 4):
        usages.clear()

        def work(n: int = n) -> None:
            threads = [
                threading.Thread(target=lambda: _group_by(table).collect(distributed=False))
                for _ in range(n)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        used, _ = _cpu_and_wall(work)
        reported = sum(u["cpu_ms"] for u in usages) / 1e3
        _check(
            f"{n} at once",
            len(usages) == n and abs(reported - used) <= _TOLERANCE * used,
            f"reported {reported:.2f} CPU-s, process used {used:.2f}",
        )


def check_learning(table) -> None:
    print("\nwhat the learning loop recorded")
    runs = max(3, active_config().optimizer.cost_calibration_min_samples)
    for kind, build in (("aggregate", _group_by), ("sort", _sort)):
        hub = core.default_hub()
        before = len(hub.op_stats_by_kind().get(kind, ()))
        used, wall = _cpu_and_wall(
            lambda build=build: [build(table).collect(distributed=False) for _ in range(runs)]
        )
        rows = hub.op_stats_by_kind().get(kind, [])[before:]
        learned = [r["cpu_utilization"] * r["threads"] for r in rows if r["cpu_utilization"] > 0]
        mean = sum(learned) / len(learned) if learned else 0.0
        print(f"    {kind}: learned share {load_cpu_utilization(hub).get(kind)}", end="")
        print(f", weight factor {learned_cpu_weight_factor(hub, kind)}")
        _check(
            f"{kind} cores",
            # The process's figure averages in planning, so the engine's may exceed it a little.
            bool(learned) and abs(mean - used / wall) <= 2 * _TOLERANCE * used / wall,
            f"learned {mean:.1f} cores busy, process kept {used / wall:.1f}",
        )


def check_memory() -> None:
    print("\ncgroup levels")
    for base in cgroup_v2_dirs():
        limit = probe.read_cgroup_bytes(f"{base}/memory.max")
        used = probe.read_cgroup_bytes(f"{base}/memory.current")
        print(f"    {base}: limit {limit} used {used}")
    limit, used = probe.effective_limit_bytes(), probe.cgroup_current_bytes()
    print(f"    binding limit {limit}, unreclaimable charge {used}")
    if limit is None or used is None:
        print("  skip headroom: nothing limits this process")
        return
    room = probe.cap_to_cgroup_headroom(1 << 62)
    _check("headroom", 0 < room <= limit - used, f"{room} of {limit}")


def check_self_throttling(table) -> None:
    print("\nself-throttling on an otherwise idle box")
    cuts: list[int] = []
    started = time.perf_counter()
    printed = -10.0
    while (elapsed := time.perf_counter() - started) < LOAD_SECONDS:
        used, wall = _cpu_and_wall(lambda: _group_by(table).collect(distributed=False))
        budget = reduced_core_budget()
        if budget is not None:
            cuts.append(budget)
        if elapsed - printed >= 10.0:
            printed = elapsed
            signals = {k: round(v, 3) for k, v in cpu_contention().items()}
            print(f"    t={elapsed:4.0f}s {used / wall:5.1f} cores busy, budget {budget} {signals}")
    _check(
        "own load is not contention",
        not cuts,
        f"fan-out cut {len(cuts)} times, to as few as {min(cuts, default=0)}"
        f" of {available_cpu_count()} cores",
    )


def main() -> int:
    require_release_build()
    print(machine_fingerprint())
    usages: list[dict] = []
    events.subscribe(
        lambda e: (
            usages.append(e.fields["usage"])
            if e.kind == events.QUERY_END and e.fields.get("usage")
            else None
        )
    )
    table = bt.from_arrow(
        bt.range(ROWS)
        .select(a=col("value"), b=(col("value") % 977).cast("float64"))
        .collect(distributed=False)
    )
    _group_by(table).collect(distributed=False)  # first touch and pool start-up
    check_overlap(table, usages)
    check_learning(table)
    check_memory()
    check_self_throttling(table)
    print(f"\n{len(_failures)} failed: {', '.join(_failures)}" if _failures else "\nall ok")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
