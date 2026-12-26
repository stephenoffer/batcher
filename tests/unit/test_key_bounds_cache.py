"""`ParquetSource.key_bounds` looks a file set's bounds up once per version of its files."""

from __future__ import annotations

import os
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher.io import ParquetSource
from batcher.io.splits import parquet as splits

pytestmark = pytest.mark.unit


def _write(folder: pathlib.Path, start: int) -> None:
    for i in range(3):
        lo = start + i * 10
        pq.write_table(pa.table({"k": [lo, lo + 9], "v": [i, i]}), folder / f"p{i}.parquet")


def test_the_same_files_are_looked_up_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, 0)
    asked: list[str] = []
    real = splits._parquet_footer
    monkeypatch.setattr(
        splits, "_parquet_footer", lambda path, fs=None: asked.append(path) or real(path, fs)
    )
    first = ParquetSource(str(tmp_path)).key_bounds("k")
    assert [(b.lo, b.hi) for b in first] == [(0, 9), (10, 19), (20, 29)]
    assert len(asked) == 3
    first.clear()  # the caller's list is its own
    again = ParquetSource(str(tmp_path)).key_bounds("k")
    assert [b.lo for b in again] == [0, 10, 20]
    assert len(asked) == 3, "a second ask for the same files walked their footers again"
    assert [b.hi for b in ParquetSource(str(tmp_path)).key_bounds("v")] == [0, 1, 2]


def test_a_rewritten_file_is_looked_up_afresh(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, 0)
    assert ParquetSource(str(tmp_path)).key_bounds("k")[0].lo == 0
    _write(tmp_path, 500)
    os.utime(tmp_path / "p0.parquet", ns=(1, 1))  # a version of its own on a coarse clock
    assert ParquetSource(str(tmp_path)).key_bounds("k")[0].lo == 500


def test_a_column_without_bounds_stays_unknown(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, 0)
    source = ParquetSource(str(tmp_path))
    assert source.key_bounds("missing") is None
    assert source.key_bounds("missing") is None
