"""CPU samplers for `cycle.py`: how busy each node was, sampled on a cadence while a query ran.

A mean over a run hides where the idle time is, so every probe keeps the time series and the
summary is computed from it: the mean busy fraction, the share of the run spent at or above a
target, and a coarse timeline. Three denominators are reported, because "utilization" means a
different thing against each and the gap between them is itself a finding:

* **granted** -- the CPUs the tightest cgroup quota above this process allows (`cpu.max`),
  read from that cgroup's own usage counter, so it counts every process under the quota (Ray
  workers included) and nothing outside it;
* **logical** -- every CPU the kernel shows (`/proc/stat`), the figure `top` and a cloud
  console report;
* **process** -- this process's own CPU time over the wall clock, in cores, which is what the
  single-node engine runs in.

Linux only; on another OS the cgroup and `/proc` readings are absent and only the process
figure is reported.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

_CGROUP = Path("/sys/fs/cgroup")


def granted_cpus() -> tuple[float, Path]:
    """The CPUs this process may use, and the cgroup whose quota binds them.

    Its affinity, capped by the tightest `cpu.max` on its cgroup path. Every level is read,
    because a container's quota is often set on a child (Anyscale puts a job in
    `workers/leaf`) rather than at the namespace's root. The directory is where the usage
    counter that quota limits lives; with no quota it is the root.
    """
    best = float(
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    where = _CGROUP
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().splitlines()[-1].split("::", 1)[-1]
    except OSError:
        return best, where
    parts = [p for p in rel.split("/") if p]
    for depth in range(len(parts) + 1):
        level = _CGROUP.joinpath(*parts[:depth])
        try:
            quota, period = (level / "cpu.max").read_text().split()[:2]
        except (OSError, ValueError):
            continue
        if quota != "max" and int(quota) / int(period) < best:
            best, where = int(quota) / int(period), level
    return best, where


def _cgroup_usage_s(level: Path) -> float | None:
    """CPU seconds the cgroup `level` has used (cgroup v2 `cpu.stat`), or None."""
    try:
        for line in (level / "cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1]) / 1e6
    except (OSError, ValueError):
        pass
    return None


def _proc_stat() -> tuple[float, float, float] | None:
    """`(busy, iowait, total)` jiffies summed over every CPU, from `/proc/stat`, or None."""
    try:
        with open("/proc/stat") as f:
            fields = [float(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    idle, iowait = fields[3], fields[4]
    total = sum(fields[:8])  # user nice system idle iowait irq softirq steal; guest is in user
    return total - idle - iowait, iowait, total


def _net_rx_bytes() -> int | None:
    """Bytes received on every interface but loopback (`/proc/net/dev`), or None."""
    try:
        lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    except OSError:
        return None
    rows = (ln.split(":", 1) for ln in lines)
    return sum(int(rest.split()[0]) for name, rest in rows if name.strip() != "lo")


@dataclass
class Series:
    """One node's samples: wall time, and per interval the busy fraction of each denominator."""

    node: str
    granted: float
    logical: int
    t: list[float] = field(default_factory=list)
    granted_busy: list[float] = field(default_factory=list)  # cores used / granted
    logical_busy: list[float] = field(default_factory=list)  # 1 - idle share of all CPUs
    iowait: list[float] = field(default_factory=list)  # iowait share of all CPUs
    process_cores: list[float] = field(default_factory=list)  # this process, in cores
    net_rx_mbps: list[float] = field(default_factory=list)  # MB/s received off the node

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class Sampler:
    """Samples this node on a side thread from `start()` to `stop()`."""

    def __init__(self, interval_s: float, node: str = "local") -> None:
        self._interval = interval_s
        self._node = node
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._series: Series | None = None

    def start(self) -> None:
        granted, self._level = granted_cpus()
        self._series = Series(self._node, granted, os.cpu_count() or 1)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cycle-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> Series:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        assert self._series is not None
        return self._series

    def _loop(self) -> None:
        s = self._series
        assert s is not None
        prev = (
            time.time(),
            _cgroup_usage_s(self._level),
            _proc_stat(),
            time.process_time(),
            _net_rx_bytes(),
        )
        while not self._stop.wait(self._interval):
            now = (
                time.time(),
                _cgroup_usage_s(self._level),
                _proc_stat(),
                time.process_time(),
                _net_rx_bytes(),
            )
            dt = now[0] - prev[0]
            if dt <= 0:
                continue
            s.t.append(now[0])
            if now[1] is not None and prev[1] is not None:
                s.granted_busy.append((now[1] - prev[1]) / dt / s.granted)
            if now[2] is not None and prev[2] is not None:
                busy, wait, total = (a - b for a, b in zip(now[2], prev[2], strict=True))
                s.logical_busy.append(busy / total if total else 0.0)
                s.iowait.append(wait / total if total else 0.0)
            s.process_cores.append((now[3] - prev[3]) / dt)
            if now[4] is not None and prev[4] is not None:
                s.net_rx_mbps.append((now[4] - prev[4]) / dt / 1e6)
            prev = now


def summarize(series: list[Series], target: float, buckets: int = 20) -> dict:
    """Mean busy fraction per denominator, the share of samples at `target` or above, a timeline.

    Per node first, then the mean over nodes, so a fleet with one hot node and seven idle ones
    reads as idle rather than as one-eighth hot. `timeline` is the node-mean granted busy
    fraction in `buckets` equal slices of the run, as integer percents.
    """

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    nodes = []
    for s in series:
        nodes.append(
            {
                "node": s.node,
                "granted_cpus": s.granted,
                "logical_cpus": s.logical,
                "granted_busy": mean(s.granted_busy),
                "logical_busy": mean(s.logical_busy),
                "iowait": mean(s.iowait),
                "at_target": mean([1.0 if x >= target else 0.0 for x in s.granted_busy]),
                "process_cores": mean(s.process_cores),
                "net_rx_mbps": mean(s.net_rx_mbps),
                "net_rx_peak_mbps": max(s.net_rx_mbps, default=None),
                "samples": len(s.t),
            }
        )

    def fleet(key: str) -> float | None:
        vals = [n[key] for n in nodes if n[key] is not None]
        return sum(vals) / len(vals) if vals else None

    timeline: list[int] = []
    stamps = [t for s in series for t in s.t]
    if stamps:
        t0, t1 = min(stamps), max(stamps)
        width = (t1 - t0) / buckets or 1.0
        for b in range(buckets):
            lo, hi = t0 + b * width, t0 + (b + 1) * width
            vals = [
                x
                for s in series
                for t, x in zip(s.t, s.granted_busy, strict=False)
                if lo <= t < hi or (b == buckets - 1 and t == hi)
            ]
            timeline.append(round(100 * sum(vals) / len(vals)) if vals else -1)
    return {
        "granted_busy": fleet("granted_busy"),
        "logical_busy": fleet("logical_busy"),
        "iowait": fleet("iowait"),
        "at_target": fleet("at_target"),
        "timeline": timeline,
        "nodes": nodes,
    }


class ClusterSampler:
    """One sampler actor per alive Ray node that offers CPUs, started and stopped together.

    A node advertising no CPUs (a cluster's head) runs no tasks and is left out, so it cannot
    dilute the fleet mean.
    """

    def __init__(self, interval_s: float) -> None:
        import ray
        from ray import cloudpickle
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        # This module is on the driver's path only (the script's own directory), so the actor
        # ships `Sampler` by value rather than by a name a worker could not import.
        cloudpickle.register_pickle_by_value(sys.modules[__name__])

        @ray.remote(num_cpus=0)
        class _NodeSampler:
            def __init__(self, node: str) -> None:
                self._sampler = Sampler(interval_s, node)

            def start(self) -> None:
                self._sampler.start()

            def stop(self) -> dict:
                return self._sampler.stop().as_dict()

        self._ray = ray
        self._actors = [
            _NodeSampler.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False)
            ).remote(n["NodeManagerAddress"])
            for n in ray.nodes()
            if n.get("Alive") and n.get("Resources", {}).get("CPU", 0) > 0
        ]

    def start(self) -> None:
        self._ray.get([a.start.remote() for a in self._actors])

    def stop(self) -> list[Series]:
        return [Series(**d) for d in self._ray.get([a.stop.remote() for a in self._actors])]
