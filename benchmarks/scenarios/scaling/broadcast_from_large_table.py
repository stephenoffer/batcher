"""A small broadcast build side filtered out of a large table, read by the workers.

    python benchmarks/scenarios/scaling/broadcast_from_large_table.py --rows 600000000 --workers 4

The planner broadcasts a build side by the size of its *output*. When that output is a filter
over a large table, somebody still has to read the table: this times the two shapes whose
build side the broadcast join reads for itself, a left join under an aggregate and an inner
join whose rows are written out. Every answer is checked before a time is printed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import batcher as bt
from envinfo import require_release_build

#: Coprime to any `--rows` that is a multiple of ten, so `x` is a permutation of the ids.
STRIDE = 7919
#: The large table is this many times the fact table.
SLICES = 6


def expected_matches(fact_rows: int, rows: int, keep: int) -> int:
    """How many fact keys the filter `x < keep` admits, counted without the engine."""
    total = 0
    for lo in range(0, fact_rows, 10_000_000):
        ids = np.arange(lo, min(lo + 10_000_000, fact_rows), dtype=np.int64)
        total += int(((ids * STRIDE) % rows < keep).sum())
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=600_000_000, help="rows of the large table")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--transport", default="flight", choices=("flight", "disk"))
    parser.add_argument("--dir", default=None, help="a directory every node can read")
    args = parser.parse_args()
    require_release_build()

    fact_rows, keep = args.rows // SLICES, args.rows // 10_000
    want = expected_matches(fact_rows, args.rows, keep)
    work = tempfile.mkdtemp(prefix="bcast_large_", dir=args.dir)
    on = {"distributed": True, "num_workers": args.workers}
    try:
        # The fact table is written by the driver alone and the large one derived from it on the
        # workers, a slice at a time: `bt.range` holds its ids on the driver.
        ids = bt.range(fact_rows)
        i = bt.col(ids.columns[0])
        ids.select(k=i, v=i % 7).write.parquet(
            f"{work}/fact", max_rows_per_file=10_000_000, distributed=False
        )
        for part in range(SLICES):
            dk = bt.col("k") + part * fact_rows
            bt.read.parquet(f"{work}/fact").select(
                dk=dk, x=(dk * STRIDE) % args.rows, w=dk % 1000
            ).write.parquet(f"{work}/large/{part}", max_rows_per_file=10_000_000, **on)
        fact = bt.read.parquet(f"{work}/fact")
        build = (
            bt.read.parquet(f"{work}/large/*/*.parquet")
            .filter(bt.col("x") < keep)
            .select("dk", "w")
        )
        left = fact.join(build, left_on="k", right_on="dk", how="left").agg(
            rows=bt.count(), matched=bt.col("w").count()
        )
        inner = fact.join(build, left_on="k", right_on="dk")
        for run in range(args.runs):
            started = time.perf_counter()
            got = left.collect(transport=args.transport, **on).to_pylist()
            print(
                f"left join, counted: run {run} {time.perf_counter() - started:.1f} s", flush=True
            )
            assert got == [{"rows": fact_rows, "matched": want}], got

            out = f"{work}/out{run}"
            started = time.perf_counter()
            inner.write.parquet(out, **on)
            print(
                f"inner join, written: run {run} {time.perf_counter() - started:.1f} s", flush=True
            )
            written = bt.read.parquet(out).agg(n=bt.count()).collect(distributed=False).to_pylist()
            assert written == [{"n": want}], (written, want)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
