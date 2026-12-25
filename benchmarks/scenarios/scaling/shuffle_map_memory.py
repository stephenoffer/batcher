"""How much memory does one distributed sort's map task need for its share of the input?

A map task range-partitions its rows and hands the buckets to the shuffle, so the buckets are
all it has to hold. This runs that task alone, in a process that has done nothing else, and
reports its peak memory against the size of the buckets it wrote.

Run:
    python benchmarks/scenarios/scaling/shuffle_map_memory.py --rows 60000000
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import batcher as bt
from envinfo import require_release_build

_BUCKETS = 8


def _peak_mib() -> float:
    """This process's peak resident memory.

    Not `getrusage`, whose figure a child inherits from the parent that started it.
    """
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0]) / 1024


def _map(work: str, rows: int) -> dict:
    from batcher.dist.executors import sort
    from batcher.dist.executors.partition_io import _partition_source
    from batcher.dist.executors.partition_io.sort_split import RangeCut, SortSplit
    from batcher.dist.executors.plan_analysis import _relabel_single_source
    from batcher.dist.shuffle_io import read_ipc

    ds = bt.read.parquet(f"{work}/in")
    plan, sid = _relabel_single_source(ds._plan)
    (part,) = _partition_source(ds._sources[sid], 1, work)
    bounds = [rows * i // _BUCKETS for i in range(1, _BUCKETS)]
    split = SortSplit(RangeCut("k", bounds, _BUCKETS, False, False))
    before = _peak_mib()
    start = time.perf_counter()
    task = getattr(sort._range_task, "_function", sort._range_task)
    paths, _metrics = task(json.dumps(plan.to_ir()), split, part, work, 0, "")
    wall = time.perf_counter() - start
    peak = _peak_mib()
    counts = [sum(b.num_rows for b in read_ipc(p)) for p in paths]
    assert counts == [rows // _BUCKETS] * _BUCKETS, counts
    size = sum(Path(p).stat().st_size for p in paths)
    return {"wall_s": wall, "peak_mib": peak - before, "buckets_mib": size / 2**20}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=60_000_000)
    parser.add_argument("--dir", default=None)
    parser.add_argument("--map-in", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.map_in:
        print(json.dumps(_map(args.map_in, args.rows)))
        return 0
    require_release_build()
    assert args.rows % _BUCKETS == 0, f"--rows must be a multiple of {_BUCKETS}"
    work = tempfile.mkdtemp(prefix="map_memory_", dir=args.dir)
    try:
        ids = bt.range(args.rows)
        i = bt.col(ids.columns[0])
        # A permutation of the ids, so every file holds keys of every bucket.
        key = (i * 7_368_787) % args.rows
        ids.select(k=key, a=i, b=i * 3, c=i * 5).write.parquet(f"{work}/in", distributed=False)
        for _ in range(3):
            command = [sys.executable, __file__, "--rows", str(args.rows), "--map-in", work]
            done = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
            got = json.loads(done.stdout.splitlines()[-1])
            print(
                f"{args.rows} rows: {got['wall_s']:.2f} s, peak {got['peak_mib']:.0f} MiB "
                f"for {got['buckets_mib']:.0f} MiB of buckets"
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
