"""Print how many cores a query keeps busy over its run, in fixed time buckets.

A query's average cores-busy hides where the idle time is: a 1.2 s query at 36 cores may be 45
throughout but one serial 200 ms stretch. This samples the process's CPU time every few
milliseconds on a side thread while the query runs warm, then prints cores busy per bucket,
so a low stretch can be lined up against what the query was doing then.

    sh python benchmarks/cluster/anyscale/busy_timeline.py --scale 100 \\
        --source /mnt/local_storage/tpch --query tpch-q17
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import batcher as bt
from envinfo import require_release_build
from sources import tables as src


def _timeline(build, interval_s: float) -> tuple[float, list[tuple[float, float]]]:
    """`(wall_s, [(t, cpu_s)])` for one run of `build`, CPU sampled every `interval_s`."""
    samples: list[tuple[float, float]] = []
    done = threading.Event()

    def sample() -> None:
        while not done.is_set():
            samples.append((time.perf_counter(), time.process_time()))
            time.sleep(interval_s)

    sampler = threading.Thread(target=sample, daemon=True)
    t0 = time.perf_counter()
    sampler.start()
    build().to_arrow()
    done.set()
    sampler.join()
    samples.append((time.perf_counter(), time.process_time()))
    return time.perf_counter() - t0, [(t - t0, c) for t, c in samples]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--query", required=True, help="comma-separated TPC-H query names")
    p.add_argument("--bucket-ms", type=float, default=50.0)
    p.add_argument("--interval-ms", type=float, default=5.0)
    args = p.parse_args()
    require_release_build()
    from suites.standard.tpch import QUERIES

    uris = src.table_uris("tpch", args.scale, args.source)
    rename = src.scan_rename("tpch", uris)
    sess = bt.Session()
    for name, uri in uris.items():
        scan = bt.read.parquet(uri)
        if rename.get(name):
            scan = scan.rename(rename[name])
        sess.register(name, scan)
    for name in args.query.split(","):

        def build(sql: str = QUERIES[name]) -> bt.Dataset:
            return sess.sql(sql)

        for _ in range(3):  # cold, then warm-up: the timeline is of a warm run
            build().to_arrow()
        wall, samples = _timeline(build, args.interval_ms / 1000.0)
        bucket = args.bucket_ms / 1000.0
        cells = []
        for k in range(int(wall / bucket) + 1):
            lo, hi = k * bucket, (k + 1) * bucket
            inside = [(t, c) for t, c in samples if lo <= t <= hi]
            if len(inside) >= 2:
                (t1, c1), (t2, c2) = inside[0], inside[-1]
                cells.append(f"{(c2 - c1) / max(t2 - t1, 1e-9):4.0f}")
        head = f"TIMELINE {name} wall_ms={wall * 1000:.0f} every {args.bucket_ms:.0f} ms:"
        print(head, flush=True)
        print("  " + " ".join(cells), flush=True)


if __name__ == "__main__":
    main()
