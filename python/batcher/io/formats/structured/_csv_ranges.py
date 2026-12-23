"""Where a CSV file may be cut into byte ranges without cutting a record in half.

A byte range is aligned to the next newline and parsed on its own, which is only right when
that newline ends a record. A quoted field may hold a newline (``1,"x\\n2,y"``), and a range
that starts after it parses the rest of the field as a record of its own: rows that are not
in the file, with keys the file never held. The single-node read parses the file whole and
gets it right, so this was a distributed-only wrong answer.

A newline ends a record exactly when it sits outside every quoted field, which is when the
number of quote characters before it is even. A doubled quote inside a field (``""``) counts
twice and leaves the parity unchanged, which is what makes the count exact for standard CSV.
It stops being exact under an escape character (``\\"`` does not toggle anything), so a file
whose escape byte appears at all is not cut.

The count needs every byte before the cut. That is a full scan over fixed-size blocks, a byte
search for the quotes in each, with the parity worked out only at the newlines nearest a cut,
and it is only worth doing where reading the file is cheap for the planner: a local file. A
remote file is read as one split rather than paying a second full download on the driver.
Correctness wins over the parallelism the ranges would buy.

Once cut, a range is parsed on the thread that reads it (`parse_record_range`), under the
column names of the header line (`header_names`) rather than with that line in front of it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

from batcher.io.stats.file_identity import FileMetaCache, file_identity

__all__ = ["header_names", "parse_record_range", "record_aligned_starts"]

_BLOCK_BYTES = 8 << 20
_STARTS = FileMetaCache(4096)


def record_aligned_starts(
    fs: Any, path: str, size: int, chunk: int, quote: str | None, escape: str | None
) -> list[int] | None:
    """Byte offsets, about `chunk` apart, at which a record of `path` begins, or None.

    Args:
        fs: The filesystem the file was listed through.
        path: The CSV file.
        size: Its size in bytes.
        chunk: The rough range size wanted.
        quote: The quote character, or None when quoting is disabled.
        escape: The escape character, or None when there is none.

    Returns:
        Ascending offsets starting at 0, each the first byte of a record. None when no
        offset can be proven to start a record, so the caller reads the file whole.
    """
    identity = file_identity(path, fs)
    key = None if identity is None else (identity, chunk, quote, escape)
    if key is not None:
        hit = _STARTS.get(key)
        if hit is not None:
            return list(hit) if hit else None
    starts = _scan(fs, path, size, chunk, quote, escape)
    if key is not None:
        _STARTS.put(key, tuple(starts or ()), weight=1)
    return starts


def _scan(
    fs: Any, path: str, size: int, chunk: int, quote: str | None, escape: str | None
) -> list[int] | None:
    # The parity of the quotes before a newline is needed only at the few newlines nearest
    # each cut, not at every byte. A running count over every byte (a 64-bit cumulative sum)
    # made this scan cost more than parsing the file on every core; finding the quotes with a
    # byte search, and counting them below a newline by binary search, costs one pass of
    # `memchr` on a file that holds none.
    quote_byte = _byte(quote)
    escape_byte = _byte(escape)
    if (quote and quote_byte is None) or (escape and escape_byte is None):
        return None  # a multi-byte quote or escape: the count below cannot see it
    escape_char = None if escape_byte is None else bytes([escape_byte])
    targets = list(range(chunk, size, chunk))
    starts = [0]
    parity = 0
    offset = 0
    ti = 0
    with fs.open(path) as fh:
        while True:
            buf = fh.read(_BLOCK_BYTES)
            if not buf:
                break
            if escape_char is not None and escape_char in buf:
                return None
            quotes = _quotes(buf, quote_byte)
            while ti < len(targets) and targets[ti] < offset + len(buf):
                at = _first_record_start(buf, quotes, parity, max(targets[ti] - offset - 1, 0))
                if at is None:
                    break  # no record starts after this target in this block; try the next
                start = offset + at
                if starts[-1] < start < size:
                    starts.append(start)
                while ti < len(targets) and targets[ti] <= start:
                    ti += 1
            if quotes is not None:
                parity = (parity + quotes.size) & 1
            offset += len(buf)
    return starts if len(starts) > 1 else None


def _quotes(buf: bytes, quote_byte: int | None) -> np.ndarray | None:
    """The positions of `quote_byte` in `buf`, or None when quoting is off."""
    if quote_byte is None:
        return None
    if bytes([quote_byte]) not in buf:
        return np.empty(0, dtype=np.intp)
    return np.flatnonzero(np.frombuffer(buf, dtype=np.uint8) == quote_byte)


def _first_record_start(buf: bytes, quotes: np.ndarray | None, parity: int, frm: int) -> int | None:
    """The offset just past the first newline at or after `frm` that ends a record, or None.

    A newline ends a record when the quotes before it, `parity` from earlier blocks plus
    those in `buf` up to it, are even. Inside a quoted field the parity can change only at a
    quote, so the search resumes after the next one; each step passes at least one quote.
    """
    while True:
        newline = buf.find(b"\n", frm)
        if newline == -1:
            return None
        if quotes is None:
            return newline + 1
        below = int(np.searchsorted(quotes, newline, side="right"))
        if (parity + below) & 1 == 0:
            return newline + 1
        if below == quotes.size:
            return None  # inside a quoted field to the end of the block
        frm = int(quotes[below]) + 1


def _byte(char: str | None) -> int | None:
    if not char:
        return None
    encoded = char.encode()
    return encoded[0] if len(encoded) == 1 else None


def header_names(header: bytes, kwargs: dict[str, Any]) -> list[str]:
    """The column names pyarrow reads from `header`, a CSV file's first line.

    Args:
        header: The line, with its line end.
        kwargs: The source's ``read_options`` and ``parse_options``; anything else is ignored.

    Returns:
        The names in file order, as a parse of the whole file would name its columns.
    """
    import pyarrow.csv as pacsv

    reader = pa.BufferReader(header)
    return pacsv.read_csv(
        reader, read_options=kwargs["read_options"], parse_options=kwargs["parse_options"]
    ).column_names


def parse_record_range(
    path: str, start: int, end: int, names: list[str], kwargs: dict[str, Any]
) -> pa.Table:
    """Bytes ``[start, end)`` of local file `path`, a whole number of records, parsed here.

    Neither the read nor the parse holds the GIL: the bytes come from one positional read
    and pyarrow parses them from an Arrow buffer, with its own threads off. A range after
    the first is parsed under the header's `names`. Prepending the header line instead
    copied the range once more while holding the GIL, and pyarrow then read it from a
    Python file object, taking the GIL for every block: with 45 ranges, a 6M-row file read
    at about a third of its cores (`csv_phases`, Anyscale).

    Args:
        path: The file, local, as a bare path or a ``file://`` URI.
        start: The first byte of the range, a record start.
        end: One past its last byte, the next record start or the file size.
        names: The header's column names (`header_names`), used when `start` is past it.
        kwargs: `pyarrow.csv.read_csv` keyword arguments; its ``read_options`` is updated.

    Returns:
        The range's rows.
    """
    import pyarrow.csv as pacsv

    with pa.OSFile(path.removeprefix("file://"), "rb") as fh:
        data = fh.read_at(end - start, start)
    kwargs["read_options"].use_threads = False
    if start:
        kwargs["read_options"].column_names = names
    return pacsv.read_csv(pa.BufferReader(data), **kwargs)
