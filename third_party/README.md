# Vendored third-party crates

Batcher builds these from source here instead of from crates.io. The workspace's
`[patch.crates-io]` section in `Cargo.toml` points at them, and `exclude = ["third_party"]` keeps
them out of the workspace's own lints and tests. The sdist keeps that patch path, so
`[tool.maturin] include` in `pyproject.toml` carries this directory into it; without it, a build
from the sdist cannot resolve the dependency.

## parquet 60.0.0

`third_party/parquet` is the crates.io release of `parquet` 60.0.0, unchanged except for the four
patches in `third_party/patches/parquet/`. The first two stop parquet-rs filling a buffer with zeros
that the decoder then overwrites in full, a pass over every decoded byte that DuckDB's reader does
not make. The third decodes runs of dictionary indices one value long without a full run-header
parse per value. The fourth moves a nullable column's packed values out to their rows a validity
byte at a time instead of one value at a time.

| Patch | Where | What it removes |
|---|---|---|
| `0001-snappy-decompress-without-zero-fill.patch` | `third_party/parquet/src/compression.rs`, `SnappyCodec::decompress` | `output_buf.resize(len, 0)` before Snappy writes the page |
| `0002-value-decode-without-zero-fill.patch` | `third_party/parquet/src/column/reader/decoder.rs`, `ColumnValueDecoderImpl::read` | `out.resize(n, T::default())` before the decoder writes the values (upstream TODO #5177) |
| `0003-rle-decode-short-runs-in-a-loop.patch` | `third_party/parquet/src/encodings/rle.rs`, `RleDecoder`; two accessors in `src/util/bit_util.rs` | a `reload` (varint parse, aligned read) per value when every run is a few values long |
| `0004-pad-nulls-a-byte-at-a-time.patch` | `third_party/parquet/src/arrow/record_reader/buffer.rs`, `ValuesBuffer::pad_nulls` for `Vec<T>` | an iterator walk that moves one value per valid row, through a bounds-checked index |

Measured on TPC-H sf100, read from local Parquet on a 64-core Anyscale node against the unpatched
build, the two together took the geometric mean over all 22 queries from 1.171x DuckDB to 1.085x,
7.7% less time, with every query faster and every answer still matching DuckDB. The first alone
was 4.2%. A `perf` profile of q1 attributed 13.9% of the scan's CPU to `memset`, from these two
sites, before the patches. Re-measured on 2026-12-15 against an unpatched build on the same node,
after `0002` was changed to set the length only once the decoder returns, they took 7.1% off
(geometric mean 0.929), 1.177x DuckDB to 1.093x, with 21 of 22 queries faster and q16 unchanged.

`0003`, measured the same way on the same day by reversing it alone on one node, took another 2.0%
off (geometric mean 0.980): q12 10.9%, q16 9.1%, q19 7.5%, and 1.095x DuckDB to 1.073x. q19's CPU
went from 83.9 s to 75.1 s. Every answer matched DuckDB in all four runs. Its record is the
2026-12-15 entry in `benchmarks/BENCHMARK_RESULTS.md`.

### What the zero-fill patches rely on

Each writes into the vector's spare capacity and moves the vector's length only after the callee
returns, to the count it reports. An error or a panic mid-decode leaves the vector at its starting
length, so no unwritten value is reachable through it. Upstream leaves it at full length instead,
holding the partly decoded values and zeros, which only a caller inspecting the vector after an
error can see. Each patch also asserts the reported count fits the slice it handed out.

- **Snappy.** `snap` writes the output slice and returns the decompressed length; `set_len` exposes
  exactly that many bytes, and `parquet` already checks it against the page header.
- **Value decode.** Taken only when `T::T` has no drop glue (`std::mem::needs_drop`), which holds for
  the integer, float, boolean and `Int96` columns and excludes the byte-array types, which keep the
  zero-fill. It relies on every `Decoder::get` writing each value it reports and reading none it
  has not written. That holds for every decoder in 60.0.0, read one by one: plain, dictionary, RLE
  booleans, delta-binary-packed, byte-stream-split and ALP.

Two limits remain, and they are why the patches are not ready to send upstream as written:

- **Both hand the callee a `&mut [T]` over uninitialized memory.** The Rust Reference counts a
  reference to an invalid value as undefined behaviour, while noting that rule is still debated.
  No unwritten value is read as a value: Snappy's fast path does copy unwritten bytes forward as
  raw bytes, which it then overwrites. But there is no fully sound form at these call sites:
  `snap` takes `&mut [u8]` and `Decoder::get` takes `&mut [T]`. A sound version needs the decoder
  API change tracked in apache/arrow-rs#5177.
- **A malformed Snappy page now fails rather than decoding with trailing zeros.** When a page's
  Snappy stream is shorter than the uncompressed size its header claims, upstream zero-pads the
  difference and decodes it; patched, the length is the bytes written, so parquet's size check
  rejects the page. Upstream's zstd path already behaves this way.

`tests/integration/test_parquet_decode_matrix.py` reads every value encoding pyarrow writes (plain,
dictionary, delta-binary-packed, byte-stream-split on floats and integers, INT96), on v1 and v2 data
pages, under Snappy, zstd and no compression, with nulls, through Batcher's native reader and holds
the result to pyarrow's own read. `crates/bc-io/tests/parquet_decode_panic.rs` pins that a decoder
panicking mid-fill leaves the vector empty; it fails on the patch as first written, which left the
unwritten tail readable.

### The RLE run loop (0003)

Parquet's RLE/bit-packing hybrid stores dictionary indices as runs, each behind a varint header.
DuckDB 1.1 writes them as RLE runs only, never bit-packed, so random low-cardinality data comes out
as runs of about one value: TPC-H's `l_shipmode` takes 1.71 bytes per value in the sf100 files
DuckDB 1.1.3 wrote, where bit-packing would take 0.375. DuckDB 1.5.4 bit-packs the same column.
parquet-rs decodes such a stream one `reload` per run, and a `perf` profile put `reload`,
`get_batch` and `get_vlq_int` at 23% of q19's CPU and of q12's.

`RleDecoder::decode_short_runs` reads the runs straight from the reader's bytes while each header is
one byte and marks an RLE run, filling (or, for `skip`, counting) as it goes. `get_batch`,
`get_batch_with_dict` and `skip` call it wherever they called `reload`, and fall back to `reload`
when it consumes nothing. It is safe code, with no `unsafe`. What it relies on:

- **It stops before anything it does not decode**: a bit-packed run, a header longer than one byte,
  the zero indicator, the end of the data, or a value shorter than its width. `reload` then reads
  exactly the bytes, and reports exactly the errors, it would have without the patch.
- **A run longer than the room left is split the way `reload` splits it**: the rest goes in
  `rle_left` and `current_value`, which the next call reads.
- **The reader is byte-aligned between runs.** A run header always starts on a byte, and
  `BitReader::aligned_remaining` aligns first, as `get_aligned` does.

A value one byte wide, which is every dictionary index under 256 entries, is read as that byte.
`bit_util::read_num_bytes` copies through a slice whose length is known only at runtime, which
compiles to a `memcpy` call, so with runs of one value the loop called `memcpy` once per value. The
byte read is the same byte, behind the same bounds check that stops the loop when the data ends.
Measured on 2026-12-17 by reversing it alone on one node (`ab-rle1`, two sf100 runs per arm), it
took the 22 queries to 0.977 of their time (0.981 without q14 and q20, the noisiest), q17
1,207 -> 1,081 ms, q4 719 -> 669, q12 888 -> 835, q19 1,378 -> 1,304; sf10 was 1.002 in one run.
Both arms of that job also carried a dictionary-expansion patch that was measured separately and
dropped (`benchmarks/BENCHMARK_RESULTS.md`, 2026-12-17); it touched only `OffsetBuffer`, never the
key decode.

The unit tests at the end of `src/encodings/rle.rs` decode random hybrid streams (one- to
three-value RLE runs, runs with two-byte headers, bit-packed groups, bit widths 1 to 32) through
`get_batch`, `get_batch_with_dict` and interleaved `skip`, and check the edge cases above.
`crates/bc-io/tests/parquet_rle_runs.rs` reads such a column through the public column reader
with reads and skips that split runs. Both fail when the run split or the value written is broken.
The vendored crate's own suite passes with them: 1,382 library tests, with the Apache
`parquet-testing` and `arrow-testing` data.

### The null padding (0004)

A nullable column's values arrive packed: the decoder writes the non-null values one after
another, and `pad_nulls` then moves each to the row the definition levels give it, from the last
row back so a value is never overwritten before it moves. Upstream walks the set bits of the
validity mask through an iterator chain and moves one value per valid row. On TPC-DS, whose fact
columns hold nulls, that walk took 10.9% of q62's CPU at sf10 over Parquet, its hottest function,
and 18.3% of q90's, second only to the dictionary decode, in a `perf` profile (`diag-dsprof`,
`prodjob_y4tekrf3caivi2xch2cknys7ye`).

The patch walks back a validity byte at a time. A table gives each of a byte's eight rows the index
of its value among the byte's packed values; all eight are loaded before any is stored, because
the packed values can overlap the rows they move to; and a null row takes `T::default()` by a
select rather than a branch. The rows at an unaligned end go one at a time. Rows below the point
where the packed values already sit in place are left alone, as upstream leaves them. A null row
above that point now holds `T::default()` where upstream left whichever value had been there, which
no reader may look at. A mask too short for the rows, or with too few valid rows above the in-place
point for the values left to place there, is an error, never a panic, as the trait requires. One
that is wrong only below that point is not noticed: the walk stops there, as upstream's early stop
does, and `pad_nulls(0, 2, 3, &[0b001])` returns `[100, 101, 0]` from `[100, 101]` either way. The
reader never builds such a mask.

The unit tests at the end of `src/arrow/record_reader/buffer.rs` compare it with upstream's
algorithm on 4,000 random masks, at null rates from none to all, with offsets on and off a byte
and a prefix of earlier rows that must not move, and check that an inconsistent mask is refused.
`crates/bc-io/tests/parquet_pad_nulls.rs` reads nullable columns through the public Arrow reader,
plain and dictionary-encoded, with batch sizes that start reads at every offset within a byte and
with a selection that skips runs of rows. Both fail when the rows are placed wrongly. Of the
crate's own `arrow` tests, the same 29 fail with and without it here, all for want of the
`parquet-testing` and `arrow-testing` data.

### Upgrading parquet

Copy the new release from `~/.cargo/registry/src/*/parquet-<version>/` over `third_party/parquet`,
apply the patches with `patch -p1` from `third_party/` (the paths are `a/parquet/...`), and update the
version here and in `Cargo.toml`. A patch that no longer applies means upstream changed the code it
edits, so check whether upstream fixed it: then drop the patch, and with it this copy once none remains.
A patch that applies cleanly is not enough on its own for `0002`: read every `Decoder::get` in the new
release, including any decoder it adds, and confirm each still writes every value it reports. For
`0003`, check that `reload` still reads a run header as `decode_short_runs` assumes.

The crate's own tests do not run inside this workspace. Copy `third_party/parquet` somewhere else,
add an empty `[workspace]` table to its `Cargo.toml`, and run `cargo test --lib` with
`PARQUET_TEST_DATA` and `ARROW_TEST_DATA` pointing at checkouts of apache/parquet-testing and
apache/arrow-testing; without them about 90 tests fail looking for their data.

### Sending them upstream

The patch paths match the arrow-rs repository, so each applies at the root of an arrow-rs checkout
with `git apply`. Because of the limits above, raise `0001` and `0002` as proposals on
apache/arrow-rs#5177 rather than as finished fixes. `0003` has no such limit. They make three
independent pull requests:

- `0001`: "parquet: decompress Snappy pages without zero-filling the output". It is a self-contained
  change to `SnappyCodec::decompress`.
- `0002`: "parquet: skip the zero-fill when decoding plain-data values". It addresses the TODO at
  `ColumnValueDecoderImpl::read` that points to apache/arrow-rs#5177, and that issue may prefer
  pushing the vector into the decoder instead.
- `0003`: "parquet: decode one-byte-header RLE runs without a reload per run". It is
  self-contained in `RleDecoder`, with two crate-private accessors on `BitReader`.

When a parquet release includes all three, delete `third_party/` and the `[patch.crates-io]` entry.
