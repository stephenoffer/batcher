"""Time from `cancel_query` to idle, per phase, and what a cancelled query leaves held.

Review action MM09 asks for the observed cancel-to-idle p99. Each workload runs on a thread
and is cancelled at a random point in a run, `--repeats` times; the seconds from the cancel to
the thread returning are recorded. After each cancel the buffer pool, the engine pool, the
admission slot, the query registry and the spill directory are compared with their figures
from before, and on a Ray cluster so is the count of running Ray tasks, which is the leaked
worker a laptop cannot show. Prints one JSON object per workload.

The single-node workloads pass ``distributed=False``, so a cluster's ``auto`` routing does not
change what is measured; the distributed one asks for four workers.

Run it on the benchmark cluster, not a laptop:

    python benchmarks/carbonite/cancel_to_idle.py --rows 4000000 --repeats 60
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa

import batcher as bt
from batcher._internal.errors import QueryCancelledError
from batcher.carbonite.memory.pool import current_process_pool, engine_pool_stats
from batcher.carbonite.policies.concurrency import process_limiter
from batcher.config import Config, active_config, config_context

_RUN = iter(range(10**9))


def _workloads(table: pa.Table, out: Path, ray_up: bool) -> dict[str, Callable[[], object]]:
    """Each run filters on a fresh literal, so no cache answers it without executing."""

    def fresh() -> bt.Dataset:
        return bt.from_arrow(table).filter(bt.col("v") > -1.0 - next(_RUN))

    local = {"distributed": False}
    work = {
        "native aggregate": lambda: fresh().group_by("k").agg(c=bt.col("v").sum()).collect(**local),
        "native sort": lambda: fresh().sort("v").collect(**local),
        "spilled aggregate": lambda: (
            fresh().group_by("k").agg(c=bt.col("v").sum()).collect(spill=True, **local)
        ),
        "spilled sort": lambda: fresh().sort("v").collect(spill=True, **local),
        "python batch function": lambda: (
            fresh()
            .map_batches(lambda b: (time.sleep(0.005), b)[1], batch_size=20_000)
            .collect(**local)
        ),
        "file write": lambda: fresh().write.parquet(str(out / f"w{next(_RUN)}")),
    }
    if ray_up:
        work["distributed aggregate"] = lambda: (
            fresh().group_by("k").agg(c=bt.col("v").sum()).collect(distributed=True, num_workers=4)
        )
    return work


def _running_ray_tasks() -> int | None:
    try:
        import ray
        from ray.util.state import list_tasks
    except ImportError:
        return None
    if not ray.is_initialized():
        return None
    return len(list_tasks(filters=[("state", "=", "RUNNING")], raise_on_missing_output=False))


def _held(spill_dir: Path) -> dict[str, object]:
    pool = current_process_pool()
    engine = engine_pool_stats()
    return {
        "pool_used": pool.used if pool is not None else 0,
        "engine_used": int(engine["used_bytes"]) if engine is not None else 0,
        "admitted": process_limiter(active_config()).stats()["active"],
        "running": len(bt.running_queries()),
        "scratch_files": sum(1 for p in spill_dir.rglob("*") if p.is_file()),
        "ray_tasks": _running_ray_tasks(),
    }


def _cancel_once(run: Callable[[], object], after_s: float) -> tuple[str, float]:
    """Start `run`, cancel it `after_s` into execution; the outcome and cancel-to-idle seconds."""
    outcome: list[str] = []

    def target() -> None:
        try:
            run()
            outcome.append("completed")
        except QueryCancelledError:
            outcome.append("cancelled")
        except BaseException as exc:
            outcome.append(f"{type(exc).__name__}: {exc}"[:200])

    thread = threading.Thread(target=target)
    thread.start()
    deadline = time.monotonic() + 60
    while thread.is_alive() and not bt.running_queries() and time.monotonic() < deadline:
        time.sleep(0.001)
    time.sleep(after_s)
    cancelled_at = time.monotonic()
    for query_id in bt.running_queries():
        bt.cancel_query(query_id)
    thread.join(600)
    return (outcome[0] if outcome else "hung"), time.monotonic() - cancelled_at


def _settle(spill_dir: Path, before: dict[str, object]) -> dict[str, object]:
    deadline = time.monotonic() + 10
    now = _held(spill_dir)
    while now != before and time.monotonic() < deadline:
        time.sleep(0.05)
        now = _held(spill_dir)
    return now


def _quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(values, q)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=4_000_000)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    table = pa.table(
        {
            "k": rng.integers(0, args.rows, args.rows),
            "v": rng.random(args.rows),
            "s": pa.array(["x" * 40] * args.rows),
        }
    )
    pick = random.Random(args.seed)
    root = Path(tempfile.mkdtemp())
    spill_dir = root / "spill"
    spill_dir.mkdir()
    base = Config()
    config = base.replace(
        memory=dataclasses.replace(
            base.memory,
            max_memory_bytes=256 << 20,
            spill_dir=str(spill_dir),
            result_cache_max_bytes=0,
        )
    )
    with config_context(config):
        ray_up = _running_ray_tasks() is not None
        for name, run in _workloads(table, root, ray_up).items():
            run()  # warm: a first run pays one-time imports
            started = time.monotonic()
            run()  # the length a random cancel point is drawn within
            span = time.monotonic() - started
            before = _held(spill_dir)
            unwinds, outcomes, leaks = [], {}, []
            for _ in range(args.repeats):
                outcome, unwind = _cancel_once(run, pick.uniform(0.0, span))
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
                if outcome == "cancelled":
                    unwinds.append(unwind)
                after = _settle(spill_dir, before)
                if after != before:
                    leaks.append(
                        {k: (before[k], after[k]) for k in before if before[k] != after[k]}
                    )
            print(
                json.dumps(
                    {
                        "workload": name,
                        "run_s": round(span, 3),
                        "outcomes": outcomes,
                        "cancel_to_idle_s": {
                            "p50": _quantile(unwinds, 0.5),
                            "p99": _quantile(unwinds, 0.99),
                            "max": max(unwinds, default=None),
                        },
                        "left_held": leaks,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
