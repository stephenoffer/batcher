"""How long do reduced unions, inequality joins and joins to nothing take on a cluster?

Five shapes that a distributed plan can answer without a shared directory, without collecting
an input on the driver, and (for a join to an empty side) without shuffling the large input:
a grouped union, a `UNION`, an `INTERSECT`, an aggregate over an inequality join, and a left
join whose right side filters to nothing. Every answer has a closed form, and a time is
reported only for a run that returned it.

Run (on a cluster):
    python benchmarks/scenarios/scaling/driver_free_reduces.py --rows 200000000 --workers 4
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import batcher as bt
from batcher._internal.errors import BatcherError
from envinfo import require_release_build

BANDS = 100
BAND_WIDTH = 1_000


def shapes(fact, dim, bands, rows: int, keys: int):
    """Each shape's name, its query, and the one row it must return."""
    c = bt.col
    shifted = fact.select(k=c("k") + keys // 2)
    total = rows * (rows - 1) // 2
    # No row of `dim` passes, and column statistics cannot show it.
    nothing = dim.filter((c("k") % 7 == 3) & (c("w") % 7 == 4))
    yield (
        "grouped union",
        fact.select("g", "v")
        .union(fact.select("g", "v"))
        .group_by("g")
        .agg(s=c("v").sum())
        .agg(n=bt.count(), s=c("s").sum()),
        {"n": 1_000, "s": 2 * total},
    )
    yield (
        "union distinct",
        fact.select("k").union(shifted, distinct=True).agg(n=bt.count()),
        {"n": keys + keys // 2},
    )
    yield (
        "intersect",
        fact.select("k").intersect(shifted).agg(n=bt.count()),
        {"n": keys - keys // 2},
    )
    yield (
        "inequality join",
        fact.select("v").join(bands, how="cross").filter(c("v") < c("lo")).agg(n=bt.count()),
        {"n": BAND_WIDTH * BANDS * (BANDS - 1) // 2},
    )
    yield (
        "left join to nothing",
        fact.join(nothing, on="k", how="left").agg(n=bt.count(), s=c("v").sum()),
        {"n": rows, "s": total},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--transport", default="flight")
    parser.add_argument("--only", action="append", help="run just this shape; repeatable")
    parser.add_argument("--dir", default=None, help="scratch directory every node can see")
    args = parser.parse_args()
    require_release_build()

    keys = args.rows // 10
    work = tempfile.mkdtemp(prefix="driver_free_", dir=args.dir)
    try:
        ids = bt.range(args.rows)
        i = bt.col(ids.columns[0])
        ids.select(v=i, k=i % keys, g=i % 1_000).write.parquet(
            f"{work}/fact", distributed=False, max_rows_per_file=10_000_000
        )
        bt.from_pydict({"k": list(range(1_000)), "w": list(range(1_000))}).write.parquet(
            f"{work}/dim", distributed=False
        )
        lows = [b * BAND_WIDTH for b in range(BANDS)]
        bt.from_pydict({"lo": lows}).write.parquet(f"{work}/bands", distributed=False)
        fact, dim, bands = (bt.read.parquet(f"{work}/{t}") for t in ("fact", "dim", "bands"))
        for run in range(args.runs):
            for name, query, want in shapes(fact, dim, bands, args.rows, keys):
                if args.only and name not in args.only:
                    continue
                start = time.perf_counter()
                try:
                    got = query.collect(
                        distributed=True, num_workers=args.workers, transport=args.transport
                    ).to_pylist()
                except BatcherError as exc:
                    print(f"run {run}: {name}: {type(exc).__name__}: {exc}"[:300], flush=True)
                    continue
                wall = time.perf_counter() - start
                assert got == [want], (name, got, want)
                print(f"run {run}: {name}: {wall:.1f} s", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
