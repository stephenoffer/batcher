"""How long does a distributed write take, and what files does it leave?

Copies one Parquet dataset to another with a filter that keeps every row, so the time is the
read and the write. Prints the wall time, the file count and the largest and smallest file. The
copy is held to the row count and checksum it must have; the time is reported only then.

Run (on a cluster):
    python benchmarks/scenarios/scaling/write_layout.py --rows 300000000 --workers 4
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import batcher as bt
from envinfo import require_release_build


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=300_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--dir", default=None, help="scratch directory every node can see")
    args = parser.parse_args()
    require_release_build()

    work = tempfile.mkdtemp(prefix="write_layout_", dir=args.dir)
    try:
        ids = bt.range(args.rows)
        i = bt.col(ids.columns[0])
        ids.select(v=i, a=(i * 7919) % 1_000_003, b=(i % 97).cast("float64")).write.parquet(
            f"{work}/in", distributed=False, max_rows_per_file=10_000_000
        )
        for run in range(args.runs):
            out = f"{work}/out{run}"
            start = time.perf_counter()
            bt.read.parquet(f"{work}/in").filter(bt.col("v") >= 0).write.parquet(
                out, distributed=True, num_workers=args.workers
            )
            wall = time.perf_counter() - start
            sizes = [os.path.getsize(f"{out}/{f}") for f in os.listdir(out) if f[:5] == "part-"]
            total = bt.read.parquet(out).agg(n=bt.col("v").count(), s=bt.col("v").sum())
            got = total.collect(distributed=False).to_pylist()
            assert got == [{"n": args.rows, "s": args.rows * (args.rows - 1) // 2}], got
            print(
                f"run {run}: {wall:.1f} s, {len(sizes)} files, "
                f"{min(sizes) >> 20} to {max(sizes) >> 20} MiB",
                flush=True,
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
