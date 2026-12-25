"""How long do a sort and a window take on one node when the input does not fit in memory?

Both partition the input to disk first and then work a bucket at a time. The partition phase
is what this measures: it reads the input in chunks and writes one batch per bucket per
chunk, so its cost is the number of chunks as much as the number of bytes. Every answer has a
closed form, and a time is reported only for a run that returned it.

Run:
    python benchmarks/scenarios/scaling/out_of_core_breakers.py --rows 200000000
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pyarrow.compute as pc

import batcher as bt
from batcher.config import active_config, config_context
from envinfo import require_release_build

#: Coprime with every row count used here, so `i * STRIDE % rows` is a permutation of `rows`.
STRIDE = 1_000_003


def run_sort(ds, rows: int) -> None:
    """Sort by the shuffled key, checking that the keys come back as 0, 1, 2, ..."""
    seen, last = 0, -1
    for batch in ds.sort("k").iter_batches():
        k = batch.column("k")
        if len(k):
            assert k[0].as_py() == last + 1
            assert pc.all(pc.equal(pc.subtract(k[1:], k[:-1]), 1)).as_py() in (True, None)
            last = k[-1].as_py()
        seen += len(k)
    assert seen == rows


def run_window(ds, rows: int) -> None:
    """Count each row's group of 100, checking the row count and the grand total."""
    out = ds.with_columns(t=bt.col("one").sum().over(partition_by="g"))
    seen = total = 0
    for batch in out.iter_batches():
        seen += batch.num_rows
        total += pc.sum(batch.column("t")).as_py() or 0
    assert (seen, total) == (rows, rows * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=200_000_000, help="a multiple of 100")
    parser.add_argument("--memory-gb", type=float, default=8.0, help="the memory budget")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    require_release_build()

    base = active_config()
    budget = int(args.memory_gb * (1 << 30))
    memory = dataclasses.replace(base.memory, max_memory_bytes=budget)
    with tempfile.TemporaryDirectory() as root, config_context(base.replace(memory=memory)):
        c = bt.col("id")
        bt.range(args.rows, name="id").select(
            k=c * STRIDE % args.rows, g=c % (args.rows // 100), one=bt.lit(1), pad=c * 7
        ).write.parquet(f"{root}/t")
        ds = bt.read.parquet(f"{root}/t")
        for run in range(args.repeats):
            for name, query in (("sort", run_sort), ("window", run_window)):
                started = time.perf_counter()
                query(ds, args.rows)
                print(f"run {run}: {name}: {time.perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
