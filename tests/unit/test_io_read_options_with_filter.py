"""A read option means the same thing with a pushed filter, and over many files, as without.

`n_rows`, `on_error` and `schema_mode` describe the *relation*, so a reader that pushes a
predicate, or that reads every file in one call, must return what the plain read returns.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import pyarrow as pa
import pyarrow.orc as po
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher.io import ParquetSource

pytestmark = pytest.mark.unit

_WRITERS = {"parquet": pq.write_table, "orc": po.write_table}


def _rows(ds: bt.Dataset) -> list[int]:
    return ds.collect().to_pydict()["a"]


def _streamed(ds: bt.Dataset) -> list[int]:
    return [v for b in ds.iter_batches() for v in b.column("a").to_pylist()]


_TERMINALS = pytest.mark.parametrize("terminal", [_rows, _streamed])


@pytest.fixture(params=sorted(_WRITERS))
def fmt(request: pytest.FixtureRequest) -> str:
    return request.param


def _write(folder: pathlib.Path, fmt: str, files: int = 4, rows: int = 10) -> str:
    for i in range(files):
        table = pa.table({"a": list(range(i * rows, (i + 1) * rows))})
        _WRITERS[fmt](table, str(folder / f"p{i}.{fmt}"))
    return f"{folder}/*.{fmt}"


@_TERMINALS
@pytest.mark.parametrize("files", [1, 4])
def test_a_row_cap_is_taken_before_the_filter(
    fmt: str, files: int, terminal: Callable, tmp_path: pathlib.Path
) -> None:
    glob = _write(tmp_path, fmt, files, rows=40 // files)
    ds = getattr(bt.read, fmt)(glob, n_rows=15)
    assert sorted(terminal(ds)) == list(range(15))
    assert sorted(terminal(ds.filter(col("a") >= 5))) == list(range(5, 15))
    assert ds.filter(col("a") >= 5).count() == 10


def test_a_row_cap_covers_all_the_chunks_together(tmp_path: pathlib.Path) -> None:
    source = ParquetSource(_write(tmp_path, "parquet"), n_rows=15)
    chunks = list(source.iter_chunks(target_bytes=1))
    assert [v for c in chunks for b in c for v in b.column("a").to_pylist()] == list(range(15))


@_TERMINALS
def test_a_filtered_read_skips_an_unreadable_file(
    fmt: str, terminal: Callable, tmp_path: pathlib.Path
) -> None:
    glob = _write(tmp_path, fmt)
    (tmp_path / f"p9.{fmt}").write_bytes(b"garbage")
    ds = getattr(bt.read, fmt)(glob, on_error="skip").filter(col("a") >= 5)
    assert sorted(terminal(ds)) == list(range(5, 40))


@_TERMINALS
def test_a_filtered_read_keeps_the_unified_schema(
    fmt: str, terminal: Callable, tmp_path: pathlib.Path
) -> None:
    _WRITERS[fmt](pa.table({"a": [1, 2]}), str(tmp_path / f"p0.{fmt}"))
    _WRITERS[fmt](pa.table({"a": [3, 4], "b": [30, 40]}), str(tmp_path / f"p1.{fmt}"))
    ds = getattr(bt.read, fmt)(f"{tmp_path}/*.{fmt}", schema_mode="union")
    kept = ds.filter(col("a") >= 2)
    assert sorted(terminal(kept)) == [2, 3, 4]
    assert sorted(terminal(ds.filter(col("b") >= 30))) == [3, 4]


@_TERMINALS
def test_a_filtered_read_takes_a_uri(fmt: str, terminal: Callable, tmp_path: pathlib.Path) -> None:
    ds = getattr(bt.read, fmt)(f"file://{_write(tmp_path, fmt)}")
    assert sorted(terminal(ds.filter(col("a") >= 5))) == list(range(5, 40))
