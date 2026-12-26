"""Bounded samples of a source, for the column statistics the driver learns.

`spread_splits` and `thinned` take one from the source itself, where a run left no scanned
batches behind. `sample_batches` cuts one from batches already scanned, for the sketches too
costly to run over all of them. All of them spread over the rows, because neighbours are alike.
"""

from __future__ import annotations

import math
import random

import pyarrow as pa

from batcher.io.source.readahead import projected_rg_bytes

__all__ = ["sample_batches", "sampler", "spread_splits", "thinned"]

# Seeds each sample's window offsets (`sample_batches`). Per call, not per process: a shared
# generator made a column's statistics depend on how many columns were measured before it.
_SAMPLE_SEED = 0x5EED

# The fewest row groups a Parquet sample is spread over. One can hold more rows than the sample
# wants, and one is a single stretch of the source.
_MIN_SPLITS = 8

# How many rows the *expensive* sketches (KLL quantiles, Misra-Gries most-common-values)
# read, however large the input is. See `sample_batches`.
#
# 262,144 rows keeps a quantile grid well inside the KLL's own ~1% rank error and resolves a
# most-common-value down to a fraction of a percent — far finer than the 5% floor that
# decides whether a key is hot. Doubling it would buy accuracy neither consumer can use.
_SKETCH_SAMPLE_ROWS = 262_144

# The most rows one sampled window holds, which is what makes the sample a spread of small
# windows rather than one long run of neighbours. See `sample_batches`.
_SKETCH_WINDOW_ROWS = 1_024


def sampler() -> random.Random:
    """The generator of one sample's window offsets, the same for every sample."""
    return random.Random(_SAMPLE_SEED)


def spread_splits(splits: list, projection: list[str] | None, *, rows: int, nbytes: int) -> list:
    """Evenly spaced row groups holding about `rows` rows, and at least a few of them.

    Args:
        splits: The source's row-group splits, in order.
        projection: The columns that will be read, or `None` for all of them.
        rows: The rows the sample wants.
        nbytes: Where the caller stops reading. No more row groups are chosen than decode to
            about this, because a longer list would be cut short and leave out the source's end.

    Returns:
        The chosen splits, in order.
    """
    total = sum(s.row_count() or 0 for s in splits)
    covering = math.ceil(len(splits) * rows / total) if total else 1
    count = min(len(splits), max(_MIN_SPLITS, covering))
    group_bytes = projected_rg_bytes(splits, projection)
    if group_bytes:
        per_split = group_bytes * sum(len(s.row_groups) for s in splits) / len(splits)
        count = max(1, min(count, int(nbytes / per_split)))
    return [splits[(2 * i + 1) * len(splits) // (2 * count)] for i in range(count)]


def thinned(batch: pa.RecordBatch, share: float, rng: random.Random) -> pa.RecordBatch:
    """`share` of `batch` in short windows, copied so the rows left out are freed."""
    rows = [i for start, size in _windows(batch, share, rng) for i in range(start, start + size)]
    return batch.take(pa.array(rows, pa.int64()))


def sample_batches(batches: list[pa.RecordBatch], columns: list[str]) -> list[pa.RecordBatch]:
    """A bounded, order-stratified sample of `batches` — for the sketches too costly to run
    over everything.

    The three learned statistics do not cost the same. HyperLogLog reads a cell in ~4 ns, so
    distinct counts are measured over every row. The KLL quantile sketch and the Misra-Gries
    most-common-value summary cost ~56 ns a cell between them, and running *those* over the
    whole input is what made the first run of a 3 ms query take 140 ms — the engine paying
    forty times a query's cost to learn statistics for the next one. They are estimators
    fitted to a distribution, and a sample identifies that distribution as well as a census
    does: at 262,144 rows the sampling error sits below the sketches' own approximation
    error, so this loses nothing they could have told us. It is what `ANALYZE` does in every
    database that has one.

    The sample is **many short windows spread evenly over the rows**: every batch contributes
    in proportion to its size, a batch owing more than `_SKETCH_WINDOW_ROWS` is cut into equal
    strata that give one window each, and an offset drawn within the stratum keeps a sorted
    batch from always donating its own low values. One long window per batch is not enough,
    because neighbouring rows are alike: on 5M rows in runs of 50,000, a value holding 4% of a
    single-batch column was measured at 0% or 19% depending on where the window fell. All of
    it is zero-copy `slice`s — no row is read in Python.

    Args:
        batches: The scanned batches to sample.
        columns: The columns to keep, so a wide source is not sliced in full.

    Returns:
        Zero-copy slices of `columns` totalling about `_SKETCH_SAMPLE_ROWS` rows, or every
        row when there are no more than that.
    """
    keep = set(columns)
    batches = [
        b.select([i for i, name in enumerate(b.schema.names) if name in keep]) for b in batches
    ]
    total = sum(b.num_rows for b in batches)
    if total <= _SKETCH_SAMPLE_ROWS:
        return batches
    fraction = _SKETCH_SAMPLE_ROWS / total
    rng = sampler()
    out: list[pa.RecordBatch] = []
    for batch in batches:
        out += [batch.slice(start, size) for start, size in _windows(batch, fraction, rng)]
    return out


def _windows(batch: pa.RecordBatch, fraction: float, rng: random.Random) -> list[tuple[int, int]]:
    """The `(start, rows)` windows holding `fraction` of `batch`, one from each equal stratum."""
    take = max(1, int(batch.num_rows * fraction))
    count = -(-take // _SKETCH_WINDOW_ROWS)
    stratum, size = batch.num_rows // count, take // count
    starts = range(0, count * stratum, stratum or 1)
    return [(start + rng.randrange(max(1, stratum - size + 1)), size) for start in starts]
