"""Does a distributed group-by finish when one worker's string keys pass 2 GiB?

Arrow's 32-bit string offsets address 2 GiB, so a worker that folds its groups into one batch
fails once their keys add up to more. Every key here is distinct and the fleet is small, which
puts all of them on few workers. The result is held to the row count
and checksum it must have; the time is reported only then.

Run (on a cluster):
    python benchmarks/scenarios/scaling/wide_string_groups.py --rows 60000000 --workers 1
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import batcher as bt
from envinfo import require_release_build


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=60_000_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--transport", default="flight")
    parser.add_argument("--dir", default=None, help="scratch directory every node can see")
    parser.add_argument(
        "--one-reducer", action="store_true", help="merge every key on one worker, in a tree"
    )
    args = parser.parse_args()
    require_release_build()

    config = bt.Config()
    if args.one_reducer:
        config = config.replace(
            distributed=replace(config.distributed, max_shuffle_partitions=1),
            flow_control=replace(config.flow_control, shuffle_fan_in=2),
        )
    work = tempfile.mkdtemp(prefix="wide_groups_", dir=args.dir)
    try:
        ids = bt.range(args.rows)
        column = ids.columns[0]
        key = bt.concat_str(
            bt.lit("a-key-of-some-forty-bytes-in-all-"), bt.col(column).cast("string")
        )
        ids.select(k=key, v=bt.col(column)).write.parquet(f"{work}/in", distributed=False)
        grouped = bt.read.parquet(f"{work}/in").group_by("k").agg(s=bt.col("v").sum())
        start = time.perf_counter()
        with bt.config_context(config):
            out = grouped.collect(
                distributed=True, num_workers=args.workers, transport=args.transport
            )
        wall = time.perf_counter() - start
        got = (out.num_rows, pc.sum(out["s"]).as_py())
        want = (args.rows, args.rows * (args.rows - 1) // 2)
        assert got == want, f"wrong result: {got} is not {want}"
        print(
            f"{args.transport}: {args.rows} string groups, {args.workers} worker(s): {wall:.1f} s"
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
