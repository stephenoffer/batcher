"""A shuffle join whose build side is filtered: how much of the probe side has to travel.

The build side keeps a tenth of its keys, and nine probe rows in ten match nothing. Read from
Parquet, a build this size is held on every node and the probe is joined where it is read, so
`--aligned off` measures the shuffle that other sources and staged results take. There
`--bloom off` ships every probe row, and `auto` drops the unmatched ones on the worker that read
them. A second join, to the whole build side, matches every row: there a filter can only cost
time, and `auto` should not build one.

    python benchmarks/scenarios/scaling/pruned_shuffle_join.py --aligned off --bloom auto
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import batcher as bt
from envinfo import require_release_build

#: One probe slice for each, so there are five probe rows to a build row before it is filtered.
#: Coprime with 10, so with a table of 10^n rows each slice holds every key once, in no order.
STRIDES = (7919, 7921, 7923, 7927, 7929)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=500_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--dir", help="a directory every node can read")
    parser.add_argument("--transport", default="flight", choices=["flight", "disk"])
    parser.add_argument("--bloom", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--aligned", default="on", choices=["on", "off"])
    args = parser.parse_args()
    require_release_build()

    work = tempfile.mkdtemp(prefix="pruned-join-", dir=args.dir)
    dims = args.rows // len(STRIDES)
    cfg = bt.Config()
    policy = {"auto": "auto", "on": True, "off": False}[args.bloom]
    distributed = dataclasses.replace(
        cfg.distributed, runtime_bloom_join=policy, aligned_execution=args.aligned == "on"
    )
    cfg = cfg.replace(distributed=distributed)
    try:
        # A key's group is its last three digits, and the filter keeps groups 0 to 99.
        ids = bt.range(dims)
        i = bt.col(ids.columns[0])
        key = (i * STRIDES[0]) % dims
        ids.select(dk=key, g=key % 1000, a=i, b=i + 1, c=i + 2).write.parquet(
            f"{work}/dim", max_rows_per_file=5_000_000, distributed=False
        )
        for part, stride in enumerate(STRIDES):
            ids.select(k=(i * stride) % dims, v=i % 11, p=i, q=i + 3).write.parquet(
                f"{work}/fact/{part}", max_rows_per_file=5_000_000, distributed=False
            )
        fact, dim = bt.read.parquet(f"{work}/fact/*/*.parquet"), bt.read.parquet(f"{work}/dim")
        shapes = {
            "filtered build": (dim.filter(bt.col("g") < 100), 100),
            "whole build": (dim, 1000),
        }
        with bt.config_context(cfg):
            for run in range(args.runs):
                for name, (build, groups) in shapes.items():
                    joined = fact.join(build, left_on="k", right_on="dk").group_by("g")
                    query = joined.agg(
                        n=bt.count(),
                        p=(bt.col("p") - bt.col("q")).sum(),
                        a=(bt.col("a") + bt.col("b") - 2 * bt.col("c")).sum(),
                    )
                    started = time.perf_counter()
                    got = query.collect(
                        distributed=True, num_workers=args.workers, transport=args.transport
                    ).to_pylist()
                    print(f"{name}: run {run} {time.perf_counter() - started:.1f} s", flush=True)
                    each = args.rows // 1000
                    assert sorted(r["g"] for r in got) == list(range(groups)), name
                    assert all(
                        (r["n"], r["p"], r["a"]) == (each, -3 * each, -3 * each) for r in got
                    ), got[:3]
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
