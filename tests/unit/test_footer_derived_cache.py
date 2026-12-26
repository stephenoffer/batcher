"""A footer's key bounds and column sizes are walked once per version of the file.

The aligned route asks a source for its per-file key bounds and column sizes for every
candidate plan it weighs, and each answer walked every row group of every footer: 23 s and
10 s of one TPC-H SF1000 suite's driver time, with the fleet idle. The walk is now cached by
the file's identity, the key the footer itself is cached by, so an overwritten file is
walked afresh rather than answered from its previous version.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher.io.filesystem import resolve_filesystem
from batcher.io.splits import parquet

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def cold_caches():
    parquet._DERIVED.clear()
    parquet._FOOTERS.clear()
    yield
    parquet._DERIVED.clear()
    parquet._FOOTERS.clear()


def _write(path, keys: list[int]) -> str:
    pq.write_table(pa.table({"k": keys, "v": [str(k) * 3 for k in keys]}), path, row_group_size=2)
    return str(path)


def _counting(monkeypatch, name: str) -> list[int]:
    calls = [0]
    inner = getattr(parquet, name)

    def counted(*args):
        calls[0] += 1
        return inner(*args)

    monkeypatch.setattr(parquet, name, counted)
    return calls


def test_key_bounds_walk_each_footer_once(tmp_path, monkeypatch):
    files = [_write(tmp_path / f"p{i}.parquet", list(range(i * 10, i * 10 + 6))) for i in range(3)]
    fs = resolve_filesystem(files[0])
    walks = _counting(monkeypatch, "_key_bounds")
    first = parquet.file_key_bounds(files, "k", fs)
    second = parquet.file_key_bounds(files, "k", fs)
    assert [(b.lo, b.hi) for b in first] == [(0, 5), (10, 15), (20, 25)]
    assert second == first
    assert walks[0] == 3  # one walk a file, not one a call


def test_an_overwritten_file_is_walked_again(tmp_path):
    path = tmp_path / "p.parquet"
    before = parquet.file_key_bounds([_write(path, [1, 2, 3])], "k", resolve_filesystem(str(path)))
    after = parquet.file_key_bounds(
        [_write(path, [100, 200, 300, 400])], "k", resolve_filesystem(str(path))
    )
    assert (before[0].lo, before[0].hi, before[0].rows) == (1, 3, 3)
    assert (after[0].lo, after[0].hi, after[0].rows) == (100, 400, 4)


def test_a_file_without_the_column_is_cached_as_unbounded(tmp_path, monkeypatch):
    files = [_write(tmp_path / "p.parquet", [1, 2])]
    fs = resolve_filesystem(files[0])
    walks = _counting(monkeypatch, "_key_bounds")
    assert parquet.file_key_bounds(files, "missing", fs) is None
    assert parquet.file_key_bounds(files, "missing", fs) is None
    assert walks[0] == 1  # the None answer is kept too, not re-derived every call


def test_column_sizes_walk_each_footer_once(tmp_path, monkeypatch):
    files = [_write(tmp_path / f"p{i}.parquet", list(range(8))) for i in range(4)]
    fs = resolve_filesystem(files[0])
    walks = _counting(monkeypatch, "_column_totals")
    first = parquet.footer_column_bytes(files, fs)
    second = parquet.footer_column_bytes(files, fs)
    assert first == second
    assert set(first) == {"k", "v"} and first["v"] > 0
    assert walks[0] == 4
