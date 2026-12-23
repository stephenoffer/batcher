"""A large CSV or NDJSON file read as parallel ranges is the file read whole.

`CSVSource` and `JSONSource` parse a large local file as record-aligned ranges on Batcher's
own threads when pyarrow's CPU pool is smaller than the cores Batcher uses, which is what
Ray's `OMP_NUM_THREADS=1` makes it (`io._concurrent.parse_range_bytes`). Each case stands in
that condition, a one-thread pyarrow pool and four usable cores, with the range floor lowered
so a small file splits, and holds the result to the same source read whole. A count of the
ranges parsed is the control that the parallel path ran at all.
"""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

import batcher as bt
from batcher.io import _concurrent
from batcher.io.formats.semistructured import json as json_source
from batcher.io.formats.structured.csv import CSVSource

pytestmark = pytest.mark.integration

_ROWS = 6_000


def _rows():
    for i in range(_ROWS):
        yield {
            "id": i,
            # Quoted newlines, a comma and a doubled quote, and most of the file's newlines
            # inside quotes, so a cut at a bare newline would split a record into rows the
            # file does not hold.
            "text": f'line {i}, with a quote " and é\n'
            + "\n".join(f"part {k}" for k in range(i % 30)),
            "maybe": None if i % 7 == 0 else i * 1.5,
            "flag": "yes" if i % 3 else "no",
        }


def _write_ndjson(path) -> None:
    lines = []
    for row in _rows():
        row["tags"] = [f"t{row['id'] % 3}"]
        if row["id"] > 5_900:
            row["late"] = row["id"]  # a field only the last rows carry
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines))  # no trailing newline


def _write_csv(path) -> None:
    def cell(value) -> str:
        if value is None:
            return ""
        text = str(value)
        return '"' + text.replace('"', '""') + '"' if any(c in text for c in '",\n') else text

    lines = ['id,"the ""text"", quoted",maybe,flag']
    lines += [",".join(cell(v) for v in row.values()) for row in _rows()]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def pools(monkeypatch):
    """Four usable cores, a 32 KiB range floor, and a pyarrow pool of `size` threads."""
    from batcher._internal import hardware

    monkeypatch.setattr(hardware, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(_concurrent, "MIN_PARSE_RANGE_BYTES", 32 << 10)

    def pyarrow_threads(size: int) -> None:
        monkeypatch.setattr(pa, "cpu_count", lambda: size)

    return pyarrow_threads


@pytest.fixture
def ranges(monkeypatch):
    """The ranges parsed on Batcher's own threads, counted across both formats."""
    parsed: list[str] = []
    json_parse, csv_range = json_source.read_json_records, CSVSource._parse_range

    def json_counting(source, parse_options, policy, read_options=None):
        # Only a range is parsed with read options of its own: pyarrow's threads off.
        if read_options is not None and not read_options.use_threads:
            parsed.append("json")
        return json_parse(source, parse_options, policy, read_options)

    def csv_counting(self, *args):
        parsed.append("csv")
        return csv_range(self, *args)

    monkeypatch.setattr(json_source, "read_json_records", json_counting)
    monkeypatch.setattr(CSVSource, "_parse_range", csv_counting)
    return parsed


_FORMATS = {"csv": (_write_csv, bt.read.csv), "json": (_write_ndjson, bt.read.json)}


def _whole_and_parallel(tmp_path, pools, kind, build):
    write, read = _FORMATS[kind]
    path = tmp_path / f"rows.{kind}"
    write(path)
    pools(4)
    whole = build(read(path)).collect()
    pools(1)
    return whole, build(read(path)).collect()


@pytest.mark.parametrize("kind", sorted(_FORMATS))
def test_the_ranges_read_back_as_the_whole_file(tmp_path, pools, ranges, kind):
    whole, parallel = _whole_and_parallel(tmp_path, pools, kind, lambda ds: ds)
    assert ranges.count(kind) > 1
    assert whole.num_rows == _ROWS
    assert parallel.schema == whole.schema
    assert parallel.equals(whole)


@pytest.mark.parametrize("kind", sorted(_FORMATS))
def test_a_projection_reads_back_as_the_whole_file_projected(tmp_path, pools, ranges, kind):
    def build(ds):
        return ds.select("flag", ds.columns[1], "id")

    whole, parallel = _whole_and_parallel(tmp_path, pools, kind, build)
    assert ranges.count(kind) > 1
    assert parallel.equals(whole)


def test_a_byte_order_mark_and_crlf_line_ends_read_back_as_the_whole_file(tmp_path, pools, ranges):
    """A range after the first takes its column names from the header parsed on its own, so
    the mark and the carriage return that end that line must not reach a name."""
    path = tmp_path / "rows.csv"
    _write_csv(path)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n"))
    pools(4)
    whole = bt.read.csv(path).collect()
    pools(1)
    parallel = bt.read.csv(path).collect()
    assert ranges.count("csv") > 1
    assert whole.column_names == ["id", 'the "text", quoted', "maybe", "flag"]
    assert parallel.equals(whole)


def test_the_csv_text_round_trips_with_its_quoted_newlines(tmp_path, pools, ranges):
    path = tmp_path / "rows.csv"
    _write_csv(path)
    pools(1)
    got = bt.read.csv(path).collect()
    assert ranges.count("csv") > 1
    assert got.column(1).to_pylist() == [row["text"] for row in _rows()]


@pytest.mark.parametrize("kind", sorted(_FORMATS))
def test_a_full_pyarrow_pool_keeps_the_single_read(tmp_path, pools, ranges, kind):
    write, read = _FORMATS[kind]
    path = tmp_path / f"rows.{kind}"
    write(path)
    pools(4)
    assert read(path).collect().num_rows == _ROWS
    assert ranges == []


@pytest.mark.parametrize("kind", sorted(_FORMATS))
def test_a_tolerant_read_keeps_the_single_read_and_drops_the_bad_line(
    tmp_path, pools, ranges, kind
):
    write, read = _FORMATS[kind]
    path = tmp_path / f"rows.{kind}"
    write(path)
    with path.open("a") as fh:
        fh.write("\n{not json\n" if kind == "json" else "1,2,3,4,5,6\n")
    pools(1)
    got = read(path, on_bad_lines="skip").collect()
    assert ranges == []
    assert got.num_rows == _ROWS
