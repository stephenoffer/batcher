"""Rows leave a distributed Python step in the source's order, as they do on one node.

The scan's splits used to be dealt out by size alone, so a worker held files that were not
next to each other. Anything that reads a row's position after the step was then wrong:
`with_row_index` numbered the rows of one file with another's positions.
"""

from __future__ import annotations

import importlib.util

import pytest

import batcher as bt
from batcher import col

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(importlib.util.find_spec("ray") is None, reason="ray not installed"),
]

ROWS = 60_000


@pytest.fixture
def mapped(tmp_path):
    path = str(tmp_path / "t")
    bt.range(ROWS, name="i").write.parquet(path, max_rows_per_file=ROWS // 6, distributed=False)
    return bt.read.parquet(path).map_batches(lambda b: b, batch_format="pyarrow")


@pytest.mark.parametrize("workers", [2, 3])
def test_a_collected_step_keeps_the_source_order(mapped, workers):
    out = mapped.collect(distributed=True, num_workers=workers)
    assert out.column("i").to_pylist() == list(range(ROWS))


@pytest.mark.parametrize("workers", [2, 3])
def test_row_numbers_after_a_step_are_the_source_positions(mapped, workers):
    out = mapped.with_row_index("r").collect(distributed=True, num_workers=workers)
    assert out.column("r").to_pylist() == out.column("i").to_pylist() == list(range(ROWS))


def test_a_limit_after_a_step_keeps_the_first_rows(mapped):
    out = mapped.limit(15_000).collect(distributed=True, num_workers=3)
    assert out.column("i").to_pylist() == list(range(15_000))


def test_a_written_step_reads_back_in_the_source_order(mapped, tmp_path):
    out = str(tmp_path / "out")
    mapped.write.parquet(out, distributed=True, num_workers=3)
    back = bt.read.parquet(out).select(col("i")).collect(distributed=False)
    assert back.column("i").to_pylist() == list(range(ROWS))
