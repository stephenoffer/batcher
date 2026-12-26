"""A filter over Parquet files prunes only on bounds that cover every row.

Kyber folds each file's footer min/max into one range per column. A file that could not be
folded in (its column typed differently, or written without statistics) used to be left out of
the range rather than voiding it. The range was then too narrow, and a filter whose matching rows
were all in that file was answered "no rows" without reading it.
"""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher.io.stats import columnar_footer

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("batcher._native", reason="native engine not built")

_EARLY, _LATE = dt.datetime(2020, 1, 1), dt.datetime(2030, 1, 1)

#: What each of two files holds, as `(values, type)`; the second holds the larger ones.
_FILES = {
    "int32-int64": (([1, 1], pa.int32()), ([2, 2], pa.int64())),
    "int64-double": (([1, 1], pa.int64()), ([2.5, 2.5], pa.float64())),
    "ms-us": (([_EARLY], pa.timestamp("ms")), ([_LATE], pa.timestamp("us"))),
    "date-ts": (([_EARLY.date()], pa.date32()), ([_LATE], pa.timestamp("us"))),
}


def _check(tmp_path, cut, sql_cut, **read):
    files = str(tmp_path / "*.parquet")
    table = f"read_parquet('{files}', union_by_name=true)"
    kept, top = duckdb.sql(
        f"SELECT count(*) FILTER (v > {sql_cut}), max(v) FROM {table}"
    ).fetchall()[0]
    ds = bt.read.parquet(files, **read)
    above = ds.filter(col("v") > cut)
    assert kept > 0, "a filter that keeps nothing cannot show rows going missing"
    assert above.count() == kept
    assert above.collect(distributed=False).num_rows == kept
    want = duckdb.sql(f"SELECT min(v), max(v) FROM {table}").fetchall()[0]
    got = ds.agg(lo=col("v").min(), hi=col("v").max()).to_pydict()
    assert (got["lo"][0], got["hi"][0]) == want
    assert top == want[1]


@pytest.mark.parametrize("native", [True, False], ids=["native", "python"])
@pytest.mark.parametrize("swap", [False, True], ids=["in-order", "swapped"])
@pytest.mark.parametrize("shape", list(_FILES))
def test_files_that_disagree_about_a_type_lose_no_rows(tmp_path, monkeypatch, shape, swap, native):
    if not native:
        monkeypatch.setattr(columnar_footer, "_native_statistics", lambda *_a: None)
    files = _FILES[shape][::-1] if swap else _FILES[shape]
    for name, (values, dtype) in zip("ab", files, strict=True):
        pq.write_table(pa.table({"v": pa.array(values, dtype)}), tmp_path / f"{name}.parquet")
    temporal = shape in ("ms-us", "date-ts")
    # Promoted as DuckDB is told to, where the default mode reads as the first file's type.
    read = {"schema_mode": "union"} if shape in ("int64-double", "date-ts") else {}
    sql_cut = "TIMESTAMP '2020-01-01'" if temporal else "1"
    _check(tmp_path, _EARLY if temporal else 1, sql_cut, **read)


@pytest.mark.parametrize("native", [True, False], ids=["native", "python"])
@pytest.mark.parametrize("values", [([1, 1], [2, 2]), (["a"], ["b"])], ids=["int", "string"])
def test_a_file_without_statistics_loses_no_rows(tmp_path, monkeypatch, values, native):
    if not native:
        monkeypatch.setattr(columnar_footer, "_native_statistics", lambda *_a: None)
    low, high = values
    pq.write_table(pa.table({"v": low}), tmp_path / "a.parquet")
    pq.write_table(pa.table({"v": high}), tmp_path / "b.parquet", write_statistics=False)
    cut = low[0]
    _check(tmp_path, cut, f"'{cut}'" if isinstance(cut, str) else str(cut))


def test_a_file_of_nulls_keeps_the_bounds(tmp_path):
    """The control: a row group with no value has no bound to give, and none is missing."""
    pq.write_table(pa.table({"v": pa.array([1, 5])}), tmp_path / "a.parquet")
    pq.write_table(pa.table({"v": pa.array([None], pa.int64())}), tmp_path / "b.parquet")
    [source] = bt.read.parquet(str(tmp_path / "*.parquet"))._sources
    stat = source.statistics().columns["v"]
    assert (stat.min, stat.max) == (1, 5)
    _check(tmp_path, 1, "1")


@pytest.mark.parametrize("native", [True, False], ids=["native", "python"])
@pytest.mark.parametrize("missing", ["a", "b"], ids=["missing-first", "missing-last"])
def test_rows_from_a_file_without_the_column_count_as_nulls(tmp_path, monkeypatch, missing, native):
    if not native:
        monkeypatch.setattr(columnar_footer, "_native_statistics", lambda *_a: None)
    with_it, without = ("b", "a") if missing == "a" else ("a", "b")
    pq.write_table(pa.table({"k": [1, 2, 3], "v": [1, 2, None]}), tmp_path / f"{with_it}.parquet")
    pq.write_table(pa.table({"k": [4, 5]}), tmp_path / f"{without}.parquet")
    files = str(tmp_path / "*.parquet")
    values, nulls = duckdb.sql(
        "SELECT count(v), count(*) FILTER (v IS NULL) "
        f"FROM read_parquet('{files}', union_by_name=true)"
    ).fetchall()[0]
    ds = bt.read.parquet(files, schema_mode="union")
    assert ds.agg(n=col("v").count()).to_pydict() == {"n": [values]}
    for keeps, want in ((col("v").is_null(), nulls), (col("v").is_not_null(), values)):
        assert ds.filter(keeps).count() == want
        assert ds.filter(keeps).collect(distributed=False).num_rows == want
