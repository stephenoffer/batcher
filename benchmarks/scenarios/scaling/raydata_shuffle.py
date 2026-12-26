"""Batcher against Ray Data's shuffle v2 on the queries that are mostly shuffle.

One engine per process, over the same Parquet files, on the same nodes. Ray Data runs its
default strategy (`--engine ray`, shards in the object store) or its disk shuffle
(`--engine ray-disk`, one file a map task, served over Arrow Flight). Every answer is checked
against values the generator makes known, so no engine is the other's oracle.

* `groups`: a group-by with ten rows to a key, where combining before the shuffle saves little.
* `join`: two large tables on a key held in no order, then a small aggregate.
* `chain`: that join, then a second one on the same key, so rows that already sit with their
  key need not move again.
* `strings`: the same group-by on a string key, which is what most real keys are.
* `sort`: a full sort written back to Parquet.

    python benchmarks/scenarios/scaling/raydata_shuffle.py --make --dir /mnt/shared/x
    python benchmarks/scenarios/scaling/raydata_shuffle.py --engine batcher --dir /mnt/shared/x
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

#: Rows to a group, and fact rows to a dimension row.
PER_KEY = 10
#: Coprime with any power of ten, so a slice holds every key once, in no order.
STRIDES = (7919, 7921, 7923, 7927, 7929, 7933, 7937, 7939, 7943, 7949)
QUERIES = ("groups", "strings", "join", "chain", "sort")


def make(root: str, rows: int) -> None:
    """Write `fact` (`rows` rows) and `dim` (one row a key), both in no key order."""
    import batcher as bt

    keys = rows // PER_KEY
    ids = bt.range(keys)
    i = bt.col(ids.columns[0])
    for part, stride in enumerate(STRIDES):
        k = (i * stride) % keys
        name = bt.concat_str(bt.lit("customer-"), k.cast("string"))
        ids.select(k=k, s=name, p=i, q=i + 3).write.parquet(
            f"{root}/fact/{part}", max_rows_per_file=2_500_000, distributed=False
        )
    dk = (i * STRIDES[0]) % keys
    ids.select(k=dk, g=dk % 100, a=i, b=i + 7).write.parquet(
        f"{root}/dim", max_rows_per_file=2_500_000, distributed=False
    )


def batcher_queries(root: str, out: str, workers: int) -> dict[str, Callable[[], object]]:
    """Each query through Batcher's distributed executor."""
    import batcher as bt

    facts, dim = sorted(Path(root).glob("fact/*/*.parquet")), f"{root}/dim"
    fact = bt.read.parquet([str(f) for f in facts])
    run = {"distributed": True, "num_workers": workers}

    def groups(key: str):
        each = fact.group_by(key).agg(n=bt.count(), p=bt.col("p").sum(), q=bt.col("q").sum())
        total = each.agg(
            groups=bt.count(), n=bt.col("n").sum(), d=(bt.col("q") - bt.col("p")).sum()
        )
        return total.collect(**run).to_pylist()[0]

    def join():
        joined = fact.select("k", "p", "q").join(bt.read.parquet(dim), on="k").group_by("g")
        got = joined.agg(
            n=bt.count(), d=(bt.col("q") - bt.col("p")).sum(), e=(bt.col("b") - bt.col("a")).sum()
        )
        return sorted(got.collect(**run).to_pylist(), key=lambda r: r["g"])

    def chain():
        counts = fact.group_by("k").agg(m=bt.count())
        joined = fact.select("k", "p", "q").join(bt.read.parquet(dim), on="k").join(counts, on="k")
        got = joined.agg(
            n=bt.count(),
            m=bt.col("m").sum(),
            d=(bt.col("q") - bt.col("p")).sum(),
            e=(bt.col("b") - bt.col("a")).sum(),
        )
        return got.collect(**run).to_pylist()[0]

    def sort():
        fact.select("k", "p", "q").sort("k").write.parquet(out, **run)

    return {
        "groups": lambda: groups("k"),
        "strings": lambda: groups("s"),
        "join": join,
        "chain": chain,
        "sort": sort,
    }


def ray_queries(
    root: str, out: str, partitions: int, *, disk: bool
) -> dict[str, Callable[[], object]]:
    """The same queries through Ray Data, on shuffle v2."""
    import ray
    from ray.data import DataContext
    from ray.data.aggregate import Count, Sum
    from ray.data.context import ShuffleStrategy

    ctx = DataContext.get_current()
    ctx.shuffle_strategy = ShuffleStrategy.SHUFFLE_V2
    ctx.use_disk_based_hash_shuffle = disk
    ctx.enable_progress_bars = False
    print(f"ray {ray.__version__}, strategy {ctx.shuffle_strategy}, disk {disk}", flush=True)
    facts = [str(f) for f in sorted(Path(root).glob("fact/*/*.parquet"))]

    def groups(key: str):
        fact = ray.data.read_parquet(facts, columns=[key, "p", "q"])
        each = fact.groupby(key, num_partitions=partitions).aggregate(
            Count(alias_name="n"), Sum("p", alias_name="p"), Sum("q", alias_name="q")
        )
        got = each.aggregate(
            Count(alias_name="groups"),
            Sum("n", alias_name="n"),
            Sum("p", alias_name="p"),
            Sum("q", alias_name="q"),
        )
        return {"groups": got["groups"], "n": got["n"], "d": got["q"] - got["p"]}

    def join():
        fact = ray.data.read_parquet(facts, columns=["k", "p", "q"])
        dim = ray.data.read_parquet(f"{root}/dim")
        joined = fact.join(dim, join_type="inner", num_partitions=partitions, on=("k",))
        sums = [Sum(c, alias_name=c) for c in ("p", "q", "a", "b")]
        got = joined.groupby("g").aggregate(Count(alias_name="n"), *sums).take_all()
        rows = [{"g": r["g"], "n": r["n"], "d": r["q"] - r["p"], "e": r["b"] - r["a"]} for r in got]
        return sorted(rows, key=lambda r: r["g"])

    def chain():
        fact = ray.data.read_parquet(facts, columns=["k", "p", "q"])
        dim = ray.data.read_parquet(f"{root}/dim")
        counts = (
            ray.data.read_parquet(facts, columns=["k"])
            .groupby("k", num_partitions=partitions)
            .aggregate(Count(alias_name="m"))
        )
        on = {"join_type": "inner", "num_partitions": partitions, "on": ("k",)}
        sums = [Sum(c, alias_name=c) for c in ("m", "p", "q", "a", "b")]
        got = fact.join(dim, **on).join(counts, **on).aggregate(Count(alias_name="n"), *sums)
        return {"n": got["n"], "m": got["m"], "d": got["q"] - got["p"], "e": got["b"] - got["a"]}

    def sort():
        ray.data.read_parquet(facts, columns=["k", "p", "q"]).sort("k").write_parquet(out)

    return {
        "groups": lambda: groups("k"),
        "strings": lambda: groups("s"),
        "join": join,
        "chain": chain,
        "sort": sort,
    }


def check(name: str, got: object, rows: int, out: str) -> None:
    """Hold one answer to what the generator made true."""
    if name in ("groups", "strings"):
        assert got == {"groups": rows // PER_KEY, "n": rows, "d": 3 * rows}, got
    elif name == "join":
        each = rows // 100
        assert got == [{"g": g, "n": each, "d": 3 * each, "e": 7 * each} for g in range(100)], got
    elif name == "chain":
        assert got == {"n": rows, "m": rows * PER_KEY, "d": 3 * rows, "e": 7 * rows}, got
    else:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        # Every file is sorted, no two files overlap, and no row is missing.
        spans, total = [], 0
        for file in Path(out).rglob("*.parquet"):
            keys = pq.read_table(file, columns=["k"])["k"].combine_chunks()
            if not len(keys):
                continue
            assert pc.all(pc.less_equal(keys[:-1], keys[1:])).as_py() is not False, file
            spans.append((keys[0].as_py(), keys[-1].as_py()))
            total += len(keys)
        spans.sort()
        assert total == rows, (total, rows)
        assert all(a[1] <= b[0] for a, b in pairwise(spans)), "files overlap"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--partitions", type=int, default=128, help="Ray Data's reduce tasks")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--dir", required=True, help="a directory every node can read")
    parser.add_argument("--make", action="store_true", help="write the input and stop")
    parser.add_argument("--engine", default="batcher", choices=["batcher", "ray", "ray-disk"])
    parser.add_argument("--only", nargs="*", default=list(QUERIES), choices=QUERIES)
    args = parser.parse_args()
    if args.make:
        make(args.dir, args.rows)
        return
    out = f"{args.dir}/out-{args.engine}"
    if args.engine == "batcher":
        from envinfo import require_release_build

        require_release_build()
        queries = batcher_queries(args.dir, out, args.workers)
    else:
        queries = ray_queries(args.dir, out, args.partitions, disk=args.engine == "ray-disk")
    failed = False
    for name in args.only:
        for run in range(args.runs):
            shutil.rmtree(out, ignore_errors=True)
            started = time.perf_counter()
            try:
                got = queries[name]()
            except Exception as exc:
                failed = True
                print(f"{args.engine} {name}: run {run} FAILED {exc!r:.300}", flush=True)
                break
            seconds = time.perf_counter() - started
            check(name, got, args.rows, out)
            print(f"{args.engine} {name}: run {run} {seconds:.1f} s", flush=True)
    shutil.rmtree(out, ignore_errors=True)
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
