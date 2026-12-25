"""Does a two-key sort still scale when one leading value holds half the rows?

A range partition keeps equal leading keys together, so without help the reducer that owns the
dominant value sorts half the relation however many workers there are. This sorts such a
relation by `(k, id)` at each worker count, with the dominant value divided by the second key
and with that division turned off, on the same data in the same process.

`id` is unique, so the sort has one right answer: every run's rows are held to that order and
to the generated relation's row count and checksum before its time is reported.

The reduce phase is reported beside the wall time. The sorted relation is collected, and moving
it to the driver costs the same whatever the split does.

Run (on a cluster with a shared mount):
    python benchmarks/scenarios/scaling/skewed_sort.py --rows 100000000 --rungs 1,4,8
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import shutil
import sys
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from batcher._internal.logging import _FIELDS_ATTR
from envinfo import machine_fingerprint, require_quiet_box, require_release_build

FILES = 64
HOT = 500


def _write_file(base: str, index: int, rows: int, total: int) -> None:
    rng = np.random.default_rng(index)
    k = rng.integers(0, 1_000_000, rows)
    k[rng.random(rows) < 0.5] = HOT
    # Every id once, scattered over the files, so the second key has to be sorted by.
    ids = (np.arange(index, total, FILES, dtype=np.int64)[:rows] * 6_700_417) % total
    table = pa.table({"k": k, "id": ids, "w": rng.random(rows)})
    pq.write_table(table, os.path.join(base, f"part_{index:03d}.parquet"))


class _Phases(logging.Handler):
    """Collects the sort's own phase timings, in milliseconds."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.ms: dict[str, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, _FIELDS_ATTR, None) or {}
        if "phase" in fields:
            self.ms[fields["phase"]] = float(fields["duration_ms"])


def _wrong(table: pa.Table, rows: int) -> str:
    """Why `table` is not the sorted relation, or "" when it is."""
    if table.num_rows != rows:
        return f"{table.num_rows} rows, expected {rows}"
    if pc.sum(table["id"]).as_py() != rows * (rows - 1) // 2:
        return "the ids are not the generated ones"
    k = table["k"].combine_chunks().to_numpy()
    ids = table["id"].combine_chunks().to_numpy()
    ordered = (k[:-1] < k[1:]) | ((k[:-1] == k[1:]) & (ids[:-1] < ids[1:]))
    return "" if ordered.all() else f"out of order at row {int(ordered.argmin())}"


def main() -> None:
    require_release_build()
    print(machine_fingerprint())
    require_quiet_box()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100_000_000)
    ap.add_argument("--rungs", default="1,4,8")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--scratch", default="/mnt/cluster_storage")
    args = ap.parse_args()

    import batcher as bt
    from batcher.config import active_config, set_config
    from batcher.dist.executors.partition_io import sort_split
    from batcher.dist.fleet import release_session_fleet

    cfg = active_config()
    set_config(cfg.replace(distributed=dataclasses.replace(cfg.distributed, ray_address="auto")))
    phases = _Phases()
    log = logging.getLogger("batcher.dist.sort")
    log.addHandler(phases)
    log.setLevel(logging.DEBUG)

    rows = args.rows - args.rows % FILES
    base = os.path.join(args.scratch, f"skewed_sort_{uuid.uuid4().hex}")
    os.makedirs(base)
    failed = False
    try:
        for i in range(FILES):
            _write_file(base, i, rows // FILES, rows)
        query = bt.read.parquet(base).sort("k", "id")
        # One run no row of the table reports, so neither side pays to warm the page cache.
        query.collect(distributed=True, num_workers=max(map(int, args.rungs.split(","))))

        off = {"target": sort_split, "attribute": "plan_hot_split", "return_value": None}
        print(f"\n{'workers':>8} {'split':>6} {'run':>4} {'wall ms':>10} {'reduce ms':>10}  check")
        for workers in map(int, args.rungs.split(",")):
            for split in (False, True):
                release_session_fleet()  # a wider fleet left warm would serve this rung too
                with nullcontext() if split else mock.patch.object(**off):
                    for run in range(args.runs):
                        phases.ms.clear()
                        started = time.perf_counter()
                        table = query.collect(distributed=True, num_workers=workers)
                        wall = (time.perf_counter() - started) * 1000.0
                        out = table.to_arrow() if hasattr(table, "to_arrow") else table
                        wrong = _wrong(out, rows)
                        failed |= bool(wrong)
                        shown = "-" if wrong else f"{wall:.0f}"
                        reduce_ms = phases.ms.get("reduce_gather_sort", float("nan"))
                        print(
                            f"{workers:>8} {'on' if split else 'off':>6} {run:>4} {shown:>10} "
                            f"{reduce_ms:>10.0f}  {wrong or 'OK'}",
                            flush=True,
                        )
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if failed:
        sys.exit("a run returned the wrong rows")


if __name__ == "__main__":
    main()
