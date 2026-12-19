"""Print how many cores a query keeps busy over its run, in fixed time buckets.

A query's average cores-busy hides where the idle time is: a 1.2 s query at 36 cores may be 45
throughout but one serial 200 ms stretch. This samples the process's CPU time every few
milliseconds on a side thread while the query runs warm, then prints cores busy per bucket,
so a low stretch can be lined up against what the query was doing then.

`--states` also reads every thread's scheduler state (`/proc/self/task/*/stat`) at each tick
and prints, per bucket, the mean number running (`R`), in uninterruptible I/O wait (`D`) and
asleep (`S`), with the thread names most often running: a stretch at one core with many
threads asleep is waiting on something, where one with many in `D` is waiting on the disk.

    sh python benchmarks/cluster/anyscale/busy_timeline.py --scale 100 \\
        --source /mnt/local_storage/tpch --query tpch-q17

`--benchmark h2o-groupby` times the H2O groupby queries over the in-memory table the benchmark
builds (`--source` is then omitted); their runs are tens of milliseconds, so pass a
`--bucket-ms` and `--interval-ms` to match.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import batcher as bt
from envinfo import require_release_build
from sources import tables as src

_SUITES = {"tpch": "suites.standard.tpch", "h2o-groupby": "suites.h2o.groupby"}


def _thread_states() -> tuple[Counter[str], Counter[str]]:
    """How many of this process's threads are in each scheduler state, and the running names."""
    states: Counter[str] = Counter()
    running: Counter[str] = Counter()
    for tid in os.listdir("/proc/self/task"):
        try:
            stat = Path(f"/proc/self/task/{tid}/stat").read_text()
        except OSError:
            continue
        name = stat[stat.index("(") + 1 : stat.rindex(")")]
        state = stat[stat.rindex(")") + 2]
        states[state] += 1
        if state == "R":
            running[name] += 1
    return states, running


def _timeline(build, interval_s: float, states: bool) -> tuple[float, list[tuple]]:
    """`(wall_s, [(t, cpu_s, states)])` for one run of `build`, sampled every `interval_s`."""
    samples: list[tuple] = []
    done = threading.Event()

    def sample() -> None:
        while not done.is_set():
            seen = _thread_states() if states else None
            samples.append((time.perf_counter(), time.process_time(), seen))
            time.sleep(interval_s)

    sampler = threading.Thread(target=sample, daemon=True)
    t0 = time.perf_counter()
    sampler.start()
    build().to_arrow()
    done.set()
    sampler.join()
    samples.append((time.perf_counter(), time.process_time(), None))
    return time.perf_counter() - t0, [(t - t0, c, st) for t, c, st in samples]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", choices=sorted(_SUITES), default="tpch")
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--source", default=None, help="the Parquet base; omit for in-memory tables")
    p.add_argument("--query", required=True, help="comma-separated query names")
    p.add_argument("--bucket-ms", type=float, default=50.0)
    p.add_argument("--interval-ms", type=float, default=5.0)
    p.add_argument("--states", action="store_true", help="also report thread states per bucket")
    args = p.parse_args()
    require_release_build()
    queries = importlib.import_module(_SUITES[args.benchmark]).QUERIES
    sess = bt.Session()
    if args.source is None:
        for name, table in src.load_tables(args.benchmark, args.scale).items():
            sess.register(name, bt.from_arrow(table))
    else:
        uris = src.table_uris(args.benchmark, args.scale, args.source)
        rename = src.scan_rename(args.benchmark, uris)
        for name, uri in uris.items():
            scan = bt.read.parquet(uri)
            if rename.get(name):
                scan = scan.rename(rename[name])
            sess.register(name, scan)
    for name in args.query.split(","):

        def build(sql: str = queries[name]) -> bt.Dataset:
            return sess.sql(sql)

        for _ in range(3):  # cold, then warm-up: the timeline is of a warm run
            build().to_arrow()
        wall, samples = _timeline(build, args.interval_ms / 1000.0, args.states)
        bucket = args.bucket_ms / 1000.0
        cells, rows = [], []
        for k in range(int(wall / bucket) + 1):
            lo, hi = k * bucket, (k + 1) * bucket
            inside = [s for s in samples if lo <= s[0] <= hi]
            if len(inside) < 2:
                continue
            (t1, c1, _), (t2, c2, _) = inside[0], inside[-1]
            busy = (c2 - c1) / max(t2 - t1, 1e-9)
            cells.append(f"{busy:4.0f}")
            seen = [st for _, _, st in inside if st is not None]
            if seen:
                states, running = Counter(), Counter()
                for st, run in seen:
                    states.update(st)
                    running.update(run)
                mean = {s: states[s] / len(seen) for s in "RDS"}
                top = ", ".join(f"{n}x{c / len(seen):.0f}" for n, c in running.most_common(3))
                rows.append(
                    f"  {lo * 1000:6.0f} ms  busy {busy:4.0f}  R {mean['R']:5.1f}  "
                    f"D {mean['D']:5.1f}  S {mean['S']:5.1f}  running: {top}"
                )
        head = f"TIMELINE {name} wall_ms={wall * 1000:.0f} every {args.bucket_ms:.0f} ms:"
        print(head, flush=True)
        print("  " + " ".join(cells), flush=True)
        for row in rows:
            print(row, flush=True)


if __name__ == "__main__":
    main()
