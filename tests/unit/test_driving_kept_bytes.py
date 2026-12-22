"""The Parquet path drives the scan whose filters keep the most bytes, not the one that reads most.

The driving scan streams and every other scan is held and hashed. TPC-H q16 joins `partsupp`
(two integers) to `part` (four columns, two of them strings) behind filters that keep 15% of
`part`. Ranked on bytes read, `part` drove and the engine held and hashed all 80M `partsupp`
rows at sf100; ranked on what each scan keeps, `partsupp` drives.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import kyber
from batcher.api.orchestration import chunked
from batcher.api.orchestration.sizing import projected_input_bytes
from batcher.api.source_stats import collect_source_stats, column_bounds_needed

pytestmark = pytest.mark.unit

_FACT, _DIM = 40_000, 20_000


def _query(tmp_path, filtered: bool):
    pq.write_table(
        pa.table({"fk": [i % _DIM for i in range(_FACT)], "v": list(range(_FACT))}),
        tmp_path / "fact.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "k": list(range(_DIM)),
                "s1": [f"name-{i:08d}-" + "x" * 40 for i in range(_DIM)],
                "s2": [f"type-{i % 97:04d}-" + "y" * 40 for i in range(_DIM)],
                "size": [i % 50 for i in range(_DIM)],
            }
        ),
        tmp_path / "dim.parquet",
    )
    fact = bt.read.parquet(str(tmp_path / "fact.parquet"))
    dim = bt.read.parquet(str(tmp_path / "dim.parquet"))
    if filtered:
        dim = dim.filter(bt.col("size") < 5)
    return fact.join(dim, left_on="fk", right_on="k").group_by("s1", "s2").agg(n=bt.col("v").sum())


def _driving(q):
    stats = collect_source_stats(q._sources, None, need_columns=column_bounds_needed(q._plan))
    opt, _, _ = kyber.optimize_full(q._plan, sources=q._sources, hub=None, source_stats=stats)
    read = {
        i: projected_input_bytes(q._sources, opt.source_projections, [i])
        for i in opt.scanned_source_ids()
    }
    driving = chunked._driving_source(q._sources, opt, read.__getitem__)
    return driving, read, chunked._kept_shares(opt)


def test_a_selectively_filtered_wide_scan_does_not_drive(tmp_path) -> None:
    q = _query(tmp_path, filtered=True)
    driving, read, kept = _driving(q)
    dim = max(read, key=read.__getitem__)
    assert read[dim] > min(read.values()), "the dimension must read more bytes for this to test"
    assert kept[dim] < 0.25, kept
    assert driving != dim


def test_control_the_same_scan_unfiltered_drives(tmp_path) -> None:
    q = _query(tmp_path, filtered=False)
    driving, read, kept = _driving(q)
    assert driving == max(read, key=read.__getitem__)
    assert all(share == 1.0 for share in kept.values()) or not kept
