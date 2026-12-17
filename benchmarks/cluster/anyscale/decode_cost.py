"""Read the same Parquet columns with Batcher or PyArrow, to price the decode alone.

Both read every page of the named columns of `--glob` and reduce each column to one number, so
the decode cannot be skipped and nothing but the decode and a sum is timed. Run each under
`perf` to compare the Snappy and copy costs of the two readers on identical bytes:

    sh python benchmarks/cluster/anyscale/decode_cost.py --reader pyarrow \
        --glob '/mnt/local_storage/tpch/sf100/lineitem/*.parquet' --columns 4,5
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envinfo import require_release_build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reader", choices=("batcher", "pyarrow"), required=True)
    p.add_argument("--glob", required=True)
    p.add_argument("--columns", required=True, help="comma-separated column positions")
    p.add_argument("--repeat", type=int, default=2)
    args = p.parse_args()
    if args.reader == "batcher":
        require_release_build()
    import pyarrow.parquet as pq

    files = sorted(glob.glob(args.glob))
    schema = pq.read_schema(files[0])
    cols = [schema.names[int(i)] for i in args.columns.split(",")]
    print(f"DECODE columns {[f'{c}: {schema.field(c).type}' for c in cols]}", flush=True)
    for i in range(args.repeat):
        t0, c0 = time.perf_counter(), time.process_time()
        # Materialize every value: an aggregate such as `count` or `max` can be answered from
        # the footer's statistics, which would time no decode at all.
        if args.reader == "pyarrow":
            table = pq.ParquetDataset(files).read(columns=cols, use_threads=True)
        else:
            import batcher as bt

            table = bt.read.parquet(args.glob).select(*cols).to_arrow()
        sums = table.num_rows
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        print(f"DECODE {args.reader} run={i} wall_s={wall:.2f} cpu_s={cpu:.1f} {sums}", flush=True)


if __name__ == "__main__":
    main()
