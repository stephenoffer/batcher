"""How fast one node reads an aligned unit's Parquet from object storage, and what moves it.

Reads disjoint sets of `lineitem` files, about one aligned unit each, through the reader the
units use (`scan_read._read_split_batches_uncached`), inside one task holding a worker node's
cores. No configuration reads a file another one read. Prints one ``READCEIL`` line per run.

    python benchmarks/cluster/adaptive/readceil.py --source s3://.../tpch/parquet --scale 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ray

_COLS = ["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]  # what TPC-H q3 reads
_CONFIGS = [
    {"name": "one read"},
    {"name": "one read"},
    {"name": "pyarrow dataset reader", "reader": "dataset"},
    {"name": "four reads", "streams": 4},
    {"name": "four pyarrow reads", "streams": 4, "reader": "dataset"},
    {"name": "raw bytes, 16 threads", "raw": 16},
    {"name": "raw bytes, 64 threads", "raw": 64},
    {"name": "one read"},
    {"name": "four reads", "streams": 4},
]


def _plan(base: str, scale: int, per_set: int, sets: int) -> tuple[list[list], list[str]]:
    """`sets` disjoint groups of `per_set` lineitem files' splits, and q3's columns' names.

    The public Ray TPC-H Parquet names its columns positionally; `scan_rename` maps them.
    """
    import batcher as bt
    from batcher.io.source import plan_splits
    from sources import tables as src

    uri = src.table_uris("tpch", scale, base)["lineitem"]
    renames = src.scan_rename("tpch", {"lineitem": uri}).get("lineitem", {})
    raw = {canonical: name for name, canonical in renames.items()}
    cols = [raw.get(c, c) for c in _COLS]
    by_file: dict[str, list] = {}
    for split in plan_splits(bt.read.parquet(uri)._sources[0], projection=cols):
        by_file.setdefault(split.path, []).append(split)
    files = sorted(by_file)
    per_set = min(per_set, len(files) // sets)
    if per_set < 1:
        raise SystemExit(f"{len(files)} files for {sets} sets")
    print(f"READCEIL-PLAN {len(files)} files, {per_set} a set", flush=True)
    groups = [files[i * per_set : (i + 1) * per_set] for i in range(sets)]
    return [[s for f in group for s in by_file[f]] for group in groups], cols


def _rx_bytes() -> int:
    """Bytes this node has received on every interface but loopback."""
    dev = Path("/proc/net/dev")
    if not dev.exists():  # not Linux: the rate reads 0, which only a local smoke run sees
        return 0
    total = 0
    for line in dev.read_text().splitlines()[2:]:
        name, _, rest = line.partition(":")
        if name.strip() != "lo":
            total += int(rest.split()[0])
    return total


def _raw(splits: list, threads: int, decoded: list[int], lock: threading.Lock) -> None:
    """Download each file `splits` names whole, `threads` at once, decoding nothing."""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.fs as pafs

    fs, _ = pafs.FileSystem.from_uri(splits[0].path)
    paths = sorted({s.path.split("://", 1)[-1] for s in splits})

    def fetch(path: str) -> int:
        with fs.open_input_stream(path) as f:
            n = 0
            while chunk := f.read(8 << 20):
                n += len(chunk)
            return n

    with ThreadPoolExecutor(threads) as pool:
        n = sum(pool.map(fetch, paths))
    with lock:
        decoded[0] += n


def _read(
    splits: list, cols: list[str], decoded: list[int], lock: threading.Lock, reader: str
) -> None:
    from batcher.dist.executors import scan_read

    if reader == "dataset":
        batches = scan_read._dataset_scan_batches(splits, cols, None)
        if batches is None:
            raise RuntimeError("the pyarrow dataset reader declined these splits")
    else:
        batches = scan_read._read_split_batches_uncached(splits, cols, None)
    n = sum(b.nbytes for b in batches)
    with lock:
        decoded[0] += n


def _windows(splits: list, window: int) -> list[tuple[str, list[int]]]:
    """The `(file, row groups)` windows the native reader cuts `splits` into."""
    rgs: dict[str, set] = {}
    for s in splits:
        rgs.setdefault(s.path, set()).update(s.row_groups)
    return [
        (path, sorted(r)[i : i + window])
        for path, r in rgs.items()
        for i in range(0, len(r), window)
    ]


class _CallClock:
    """Wraps the native window read to count its calls and the seconds they took."""

    def __init__(self) -> None:
        from batcher.io.formats.structured import _parquet_native

        self._inner = _parquet_native.read_row_groups_filtered
        self.lock, self.calls, self.seconds = threading.Lock(), 0, 0.0
        _parquet_native.read_row_groups_filtered = self._timed

    def _timed(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return self._inner(*args, **kwargs)
        finally:
            with self.lock:
                self.calls += 1
                self.seconds += time.perf_counter() - t0

    def take(self) -> tuple[int, float]:
        with self.lock:
            out, self.calls, self.seconds = (self.calls, self.seconds), 0, 0.0
        return out


def _measure(sets: list, cols: list[str], configs: list[dict]) -> list[dict]:
    from batcher.dist.executors import scan_read
    from batcher.io.source.readahead import native_read_budget, task_memory_share

    clock = _CallClock()

    out, start = [], 0
    for cfg in configs:
        chunk = sets[start : start + cfg.get("streams", 1)]
        start += len(chunk)
        scan_read._NATIVE_RG_WINDOW = cfg.get("window", 8)
        if cfg.get("budget"):
            os.environ["BATCHER_NATIVE_READ_BUDGET_BYTES"] = str(cfg["budget"])
        else:
            os.environ.pop("BATCHER_NATIVE_READ_BUDGET_BYTES", None)
        decoded, lock = [0], threading.Lock()
        footer = sum(int(getattr(s, "nbytes", 0) or 0) for group in chunk for s in group)
        clock.take()
        rx0, cpu0, t0 = _rx_bytes(), time.process_time(), time.perf_counter()
        if cfg.get("raw"):
            threads = [threading.Thread(target=_raw, args=(chunk[0], cfg["raw"], decoded, lock))]
        else:
            reader = cfg.get("reader", "native")
            threads = [
                threading.Thread(target=_read, args=(g, cols, decoded, lock, reader)) for g in chunk
            ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        rx = _rx_bytes() - rx0
        calls, call_s = clock.take()
        siblings = scan_read._scan_cache_siblings()
        out.append(
            {
                **cfg,
                "streams": len(chunk),
                "wall_s": round(wall, 2),
                "footer_mb": round(footer / 1e6),
                "decoded_mb": round(decoded[0] / 1e6),
                "footer_mbps": round(footer / 1e6 / wall),
                "decoded_mbps": round(decoded[0] / 1e6 / wall),
                "cores_busy": round((time.process_time() - cpu0) / wall, 1),
                "native_calls": calls,
                "native_call_mean_s": round(call_s / calls, 3) if calls else None,
                "native_in_flight": round(call_s / wall, 1),  # mean calls running at once
                "rx_mb": round(rx / 1e6),
                "rx_mbps": round(rx / 1e6 / wall),
                "depth": scan_read._native_read_depth(
                    _windows(chunk[0], scan_read._NATIVE_RG_WINDOW), chunk[0], cols
                ),
                "budget_mb": native_read_budget(siblings) >> 20,
                "share_gb": task_memory_share(siblings) >> 30,
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True)
    p.add_argument("--scale", type=int, default=1000)
    p.add_argument("--files", type=int, default=8, help="files per unit-sized set")
    p.add_argument("--cpus", type=int, default=15, help="cores the reading task holds")
    args = p.parse_args()
    from envinfo import require_release_build

    require_release_build()  # a dev-profile engine decodes several times slower
    ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False)
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    sets, cols = _plan(
        args.source, args.scale, args.files, sum(c.get("streams", 1) for c in _CONFIGS)
    )
    node = next(
        n["NodeID"] for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU", 0) >= args.cpus
    )
    from batcher.dist.executors.ray_runtime.scheduling import worker_runtime_env

    place = NodeAffinitySchedulingStrategy(node, soft=False)
    task = ray.remote(_measure).options(
        num_cpus=args.cpus, scheduling_strategy=place, runtime_env=worker_runtime_env()
    )
    for row in ray.get(task.remote(sets, cols, _CONFIGS)):
        print("READCEIL", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
