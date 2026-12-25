"""Which processes spend a distributed query's CPU, and how much of it does the query report?

`cpu_metrics_fidelity.py` compares a query's reported CPU with whole-node samples, so it cannot
tell engine work that went unreported from Ray's own cost. This reads every process's CPU clock
on every node through the query and adds the time up by process title, which Ray sets to the task
or actor a worker is running. What the workers spent is what the query should report.

It runs a group-by, a sort, a join and a stateful UDF over both shuffle transports, then writes
each result from the workers. A query fails when any round reports more than `_MAX_REPORTED` of
what the worker processes used, when no round reports `_MIN_REPORTED` of it, or when two routes
disagree about the answer. `--device` runs the device tier in place of the disk shuffle, on a
cluster with GPUs.

The driver is shown but not compared. A distributed query reports its workers: the driver's process
is the user's own program, so its CPU cannot be put down to one query.

Run (needs a Ray cluster and the source described in `cpu_metrics_fidelity.py`):
    python benchmarks/cluster/cpu_attribution.py
"""

from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from envinfo import machine_fingerprint, require_release_build

SOURCE = os.environ.get("BATCHER_FIDELITY_SOURCE", "/mnt/cluster_storage/batcher_util_probe")
_MIN_REPORTED = 0.90
_MAX_REPORTED = 1.05
_ROUNDS = 3
_STARTING = "a worker process starting"
#: Ray's own processes, which carry the same title prefix as its tasks.
_RAYS_OWN = ("ray::DashboardAgent", "ray::RuntimeEnvAgent")


@ray.remote(num_cpus=0, max_concurrency=2)
class _ProcessClock:
    """Adds up every process's CPU on this node by title, polled so short tasks are seen."""

    def __init__(self) -> None:
        self._running = False
        self._spent: collections.Counter = collections.Counter()

    def start(self, driver: tuple[str, int]) -> None:
        self._driver = driver[1] if driver[0] == os.uname().nodename else None
        self._running = True
        self._spent = collections.Counter()
        self._last: dict = {}
        self._poll(first=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._running = False
        self._thread.join()
        self._poll()
        return dict(self._spent)

    def _loop(self) -> None:
        while self._running:
            time.sleep(0.1)
            self._poll()

    def _poll(self, first: bool = False) -> None:
        import psutil

        for proc in psutil.process_iter(["pid", "create_time", "cmdline", "name", "cpu_times"]):
            info = proc.info
            if info["cpu_times"] is None:
                continue
            key = info["pid"], info["create_time"]
            cpu = info["cpu_times"].user + info["cpu_times"].system
            title = _title(info["pid"], info["cmdline"] or [info["name"]], self._driver)
            before, was = self._last.get(key, (cpu if first else 0.0, title))
            # The time behind an idle worker was spent by the task it has just finished.
            self._spent[was if title == "ray::IDLE" else title] += cpu - before
            self._last[key] = cpu, was if title == "ray::IDLE" else title


def _title(pid: int, cmdline: list[str], driver: int | None) -> str:
    if pid == os.getpid():
        return "this probe"
    head = " ".join(cmdline)
    if head.startswith("ray::"):
        return head.split("(")[0].split(".")[0].strip()
    if pid == driver:
        return "driver"
    if "default_worker.py" in head or "setup_worker.py" in head:
        return _STARTING
    return os.path.basename(cmdline[0].split()[0]) if cmdline[0].split() else "?"


def _is_ours(title: str) -> bool:
    """Whether a title is Batcher's own: a task or an actor, and not this probe."""
    return title.startswith("ray::") and title not in _RAYS_OWN and "_ProcessClock" not in title


class _Model:
    """A UDF with state, so it runs on a pool of actors."""

    def __call__(self, batch):
        import pyarrow.compute as pc

        for _ in range(4):
            pc.sort_indices(batch["b"])
        return batch


class _Run(NamedTuple):
    """One timed run: what the query reported beside what every process used."""

    wall: float
    reported: float
    spent: collections.Counter
    answer: tuple

    def used(self) -> float:
        """CPU-seconds spent in Batcher's own worker processes."""
        return sum(cpu for title, cpu in self.spent.items() if _is_ours(title))

    def share(self) -> float:
        """How much of that the query reported."""
        return self.reported / used if (used := self.used()) else 0.0


def _run_query(query, how: dict):
    """Run `query`: its rows as a table, or the manifest when `how` says where to write them."""
    if (path := how.get("write")) is not None:
        return query.write.parquet(path, distributed=True)
    return query.collect(**how)


def _answer(result) -> tuple:
    """The row count and one column's total, which a write leaves as None."""
    if not hasattr(result, "column"):
        return result.total_rows, None
    return result.num_rows, sum(result.column(result.num_columns - 1).to_pylist())


def _measure(query, how: dict, clocks: list, finished: list[dict]) -> _Run:
    """Run `query` once with every node's clock on."""
    finished.clear()
    ray.get([c.start.remote((os.uname().nodename, os.getpid())) for c in clocks])
    started = time.monotonic()
    result = _run_query(query, how)
    wall = time.monotonic() - started
    spent: collections.Counter = collections.Counter()
    for part in ray.get([c.stop.remote() for c in clocks]):
        spent.update(part)
    reported = sum((f.get("usage") or {}).get("cpu_ms", 0.0) for f in finished) / 1e3
    return _Run(wall, reported, spent, _answer(result))


def main() -> int:
    require_release_build()
    print(machine_fingerprint())
    if "--device" in sys.argv:
        # Ahead of this directory, because each has its own `_ray_env`.
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu_backend"))
        from cluster_env import init_gpu_cluster  # puts cuDF on the workers' path

        init_gpu_cluster()
    else:
        from _ray_env import init_batcher_ray

        init_batcher_ray()

    import batcher as bt
    from batcher import col
    from batcher._internal import events

    finished: list[dict] = []
    events.subscribe(
        lambda event: finished.append(event.fields) if event.kind == events.QUERY_END else None
    )
    clocks = [
        _ProcessClock.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
        ).remote()
        for node in ray.nodes()
        if node.get("Alive")
    ]

    ds = bt.read.parquet(SOURCE)
    small = ds.filter(col("a") < 20_000_000)
    queries = {
        "group_by": ds.group_by(k=col("a") % 200_000).agg(s=col("b").sum(), n=col("a").count()),
        "sort": small.sort("b", "a").select(b=col("b")),
        # Over a union, which the co-partitioned join declines, so it really shuffles.
        "join": small.union(small)
        .join(ds.select(a=col("a"), c=col("b")), on="a")
        .agg(s=col("c").sum()),
        "actors": small.map_batches(_Model, input_columns=["a", "b"])
        .group_by(k=col("a") % 1000)
        .agg(s=col("b").sum()),
    }
    routes: dict[str, dict] = {"flight": {"distributed": True, "transport": "flight"}}
    if "--device" in sys.argv:
        routes["device"] = {"backend": "gpu"}
        del queries["actors"]  # a UDF never runs on the device tier
    else:
        routes["disk"] = {"distributed": True, "transport": "disk"}
        routes["write"] = {"write": f"{SOURCE}_written"}
    bad = 0
    answers: dict[str, tuple] = {}
    for route, how in routes.items():
        for name, query in queries.items():
            _run_query(query, how)  # workers up, source cached
            rounds = [_measure(query, how, clocks, finished) for _ in range(_ROUNDS)]
            # A task's account opens after its process has imported Batcher, so a round with
            # new workers reports less than they used. One round has to be free of that, and
            # none may report more than was used.
            judged = max(rounds, key=_Run.share)
            for run in rounds:
                share = run.share()
                ok = share <= _MAX_REPORTED and (run is not judged or share >= _MIN_REPORTED)
                bad += not ok
                verdict = "FAIL" if not ok else "ok" if run is judged else "-"
                print(
                    f"{verdict:4} {route:6} {name:8} wall {run.wall:6.2f}s  reported"
                    f" {run.reported:7.2f} of {run.used():7.2f} CPU-s in its workers"
                    f" ({share:.0%}); starting workers {run.spent[_STARTING]:.2f},"
                    f" all processes {sum(run.spent.values()):.2f}"
                )
                # The rows and one column's total, so a transport that loses rows cannot look
                # cheap.
                rows, total = answers.setdefault(name, run.answer)
                if run.answer[0] != rows or not (
                    run.answer[1] is None or math.isclose(run.answer[1], total, rel_tol=1e-9)
                ):
                    bad += 1
                    print(f"FAIL {route} {name} answered {run.answer}, flight {(rows, total)}")
            for title, cpu in judged.spent.most_common(12):
                print(f"       {cpu:8.2f}  {title}{'' if _is_ours(title) else '  (not counted)'}")
    if "--device" in sys.argv:
        from batcher.api.terminal.gpu_backend.audit import gpu_ledger

        ledger = gpu_ledger().snapshot()
        print("device ledger", ledger)
        bad += not ledger["ran"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
