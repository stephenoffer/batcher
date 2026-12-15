# Vendored third-party crates

Batcher builds these from source here instead of from crates.io. The workspace's
`[patch.crates-io]` section in `Cargo.toml` points at them, and `exclude = ["third_party"]` keeps
them out of the workspace's own lints and tests. The sdist keeps that patch path, so
`[tool.maturin] include` in `pyproject.toml` carries this directory into it; without it, a build
from the sdist cannot resolve the dependency.

## parquet 60.0.0

`third_party/parquet` is the crates.io release of `parquet` 60.0.0, unchanged except for the two
patches in `third_party/patches/parquet/`. Both stop parquet-rs filling a buffer with zeros that the
decoder then overwrites in full, a pass over every decoded byte that DuckDB's reader does not make.

| Patch | Where | What it removes |
|---|---|---|
| `0001-snappy-decompress-without-zero-fill.patch` | `third_party/parquet/src/compression.rs`, `SnappyCodec::decompress` | `output_buf.resize(len, 0)` before Snappy writes the page |
| `0002-value-decode-without-zero-fill.patch` | `third_party/parquet/src/column/reader/decoder.rs`, `ColumnValueDecoderImpl::read` | `out.resize(n, T::default())` before the decoder writes the values (upstream TODO #5177) |

Measured on TPC-H sf100, read from local Parquet on a 64-core Anyscale node against the unpatched
build, the two together took the geometric mean over all 22 queries from 1.171x DuckDB to 1.085x,
7.7% less time, with every query faster and every answer still matching DuckDB. The first alone
was 4.2%. A `perf` profile of q1 attributed 13.9% of the scan's CPU to `memset`, from these two
sites, before the patches.

### What they rely on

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
  raw bytes, which it then overwrites. But there is no fully sound form at these call sites: `snap` takes `&mut [u8]` and `Decoder::get` takes
  `&mut [T]`. A sound version needs the decoder API change tracked in apache/arrow-rs#5177.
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

### Upgrading parquet

Copy the new release from `~/.cargo/registry/src/*/parquet-<version>/` over `third_party/parquet`,
apply the patches with `patch -p1` from `third_party/` (the paths are `a/parquet/...`), and update the
version here and in `Cargo.toml`. A patch that no longer applies means upstream changed the code it
edits, so check whether upstream fixed it: then drop the patch, and with it this copy once none remains.
A patch that applies cleanly is not enough on its own for `0002`: read every `Decoder::get` in the new
release, including any decoder it adds, and confirm each still writes every value it reports.

### Sending them upstream

The patch paths match the arrow-rs repository, so each applies at the root of an arrow-rs checkout
with `git apply`. Because of the limits above, raise them as proposals on apache/arrow-rs#5177 rather
than as finished fixes. They make two independent pull requests:

- `0001`: "parquet: decompress Snappy pages without zero-filling the output". It is a self-contained
  change to `SnappyCodec::decompress`.
- `0002`: "parquet: skip the zero-fill when decoding plain-data values". It addresses the TODO at
  `ColumnValueDecoderImpl::read` that points to apache/arrow-rs#5177, and that issue may prefer
  pushing the vector into the decoder instead.

When a parquet release includes both, delete `third_party/` and the `[patch.crates-io]` entry.
