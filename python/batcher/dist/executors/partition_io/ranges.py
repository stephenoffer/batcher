"""Range partitioning: split rows by *value* into globally ordered buckets.

The distributed and out-of-core sorts both work the same way — sample the leading key's
distribution, cut it into `n` ordered ranges, and route each row to its range — so the buckets
concatenate, in bucket order, into a globally sorted result with **no final merge**.

This lives in one module because every sort path must partition *identically*. When the
out-of-core sort re-derived this logic in NumPy instead of calling it, it put the null bucket
at the wrong end for a descending sort and silently returned unsorted data. The per-row work
belongs in Rust (`nat.range_partition_batches`); the only thing Python decides is where the
boundaries fall.
"""

from __future__ import annotations

import pyarrow as pa

from batcher._internal.native import engine
from batcher.dist.sort_boundaries import grid_kind_of

__all__ = [
    "SAMPLE_PROBS",
    "bucketize",
    "hot_key_share",
    "hot_sub_bucket",
    "isolate_hot_value",
    "merge_boundaries",
    "plan_hot_split",
    "sample_key_grid",
    "sample_probs",
    "split_hot_bucket",
]


# Per-sampler CDF granularity: a fine grid (33 probe points) so the merged boundaries
# balance the ranges well. Precision affects only balance, never the result. Shared by
# every range-partitioning path — the Ray sort (`executors/sort.py`), the Flight sort
# (`flight_sort.py`), and the out-of-core sort/window (`spill_breakers.py`) — so they
# all sample the same way. `sample_probs` derives the count from the bucket-to-sampler ratio
# instead, and every distributed path uses it; this constant remains the floor it clamps to,
# and the grid the out-of-core sort uses (where the samplers are morsels and vastly
# outnumber the buckets, so the floor is what the derivation would return anyway).
SAMPLE_PROBS: list[float] = [i / 32 for i in range(33)]

# Samples the pooled grids must place in each bucket. Imbalance is governed by this one
# number — not by the grid size and not by the bucket count alone — and it is a measured
# knee rather than a derivation: over a heavy-tailed key (lognormal, 2M rows), the busiest
# bucket runs 2.0-7.7x the mean at 4 samples per bucket, 1.09-1.78x at 16, 1.03-1.52x at 32,
# and 1.02-1.07x at 64, after which it barely moves. 64 is where the curve flattens.
_SAMPLES_PER_BUCKET = 64
# Floor on a sampler's probe count: the historical 32-interval grid, which is already inside
# a percent of even when there are no more buckets than samplers.
_MIN_PROBES = 32
# Upper bound on a sampler's probe count. The grid crosses the network once per sampler and
# is merged on the driver, so `samplers x probes` is a driver-side sort; 1024 keeps a
# thousand-worker shuffle's merge at a million values (a few MB, sub-second) while covering
# a 16x bucket-to-sampler ratio at the target accuracy.
_MAX_PROBES = 1024


def sample_probs(n_buckets: int, n_samplers: int) -> list[float]:
    """The probabilities one sampler should probe its key distribution at, to cut
    `n_buckets` ranges from `n_samplers` merged grids without imbalancing them.

    A fixed grid is the wrong shape here, and the reason is arithmetic rather than taste.
    Boundaries are cut from the *pooled* grids, so what decides how precisely one can be
    placed is how many pooled samples fall in the bucket it bounds — `g·S/P` for `g`
    intervals per sampler, `S` samplers and `P` buckets. That quantity, not `g`, is what the
    imbalance tracks, and a fixed `g` lets it fall as `P/S` rises. Solving it for a target
    gives ``g = samples_per_bucket · P / S``, floored so a narrow cut never samples more
    coarsely than the constant did.

    The reduce side is sized by volume and by the learned fan-out, so `P` routinely runs
    several times the sampler count, and that is exactly where the constant failed. Measured
    over a lognormal key at 2M rows, busiest bucket against the mean: at 8 samplers and 32
    buckets, **1.98x** with the fixed grid and 1.03x with this one; at 16 and 128, **3.95x**
    against 1.04x; at 32 and 256, **7.69x** against 1.07x; at 64 and 512, **15.2x** against
    1.18x. The failure grows with the cluster, which is the part that matters: a reducer
    carrying fifteen times its share *is* the reduce phase, while every other reducer sits
    finished — so it comes straight off the speedup that widening the shuffle bought.

    Balance only, never the result: buckets are globally ordered for *any* monotone boundary
    list, so a coarse grid costs a slow reducer and can never cost a row or an ordering.

    Args:
        n_buckets: The number of ranges the boundaries will cut.
        n_samplers: How many independent grids will be merged, one per source partition.

    Returns:
        Ascending probabilities from 0 to 1 inclusive, at least `_MIN_PROBES` intervals.

    Examples:
        .. doctest::

            >>> from batcher.dist.executors.partition_io import sample_probs
            >>> len(sample_probs(8, 8)) - 1        # one bucket per sampler
            64
            >>> len(sample_probs(64, 8)) - 1       # eight buckets per sampler: eight times finer
            512
            >>> len(sample_probs(2, 64)) - 1       # fewer buckets than samplers: the floor
            32
    """
    buckets = max(1, n_buckets)
    samplers = max(1, n_samplers)
    wanted = -(-_SAMPLES_PER_BUCKET * buckets // samplers)  # ceil
    g = min(_MAX_PROBES, max(_MIN_PROBES, wanted))
    return [i / g for i in range(g + 1)]


def range_partitionable(dtype: pa.DataType) -> bool:
    """Whether a leading key of `dtype` can be range-partitioned into ordered buckets.

    The answer is the intersection of what [`sample_key_grid`] can summarize (a numeric KLL
    sketch, or a lexical grid over a text or binary key) and what `bucketize`'s Rust range
    partitioner will route (`RuntimeError::NonNumericRangeKey` otherwise). Anything else —
    Boolean, List, Struct — has to stay on the materializing operator, which costs memory and
    never correctness.

    Binary was in the "anything else" list until the byte-key sort landed, and it is the entry
    that cost the most: a fixed-width key over a wide payload is the canonical large-sort
    shape, and refusing it here meant the whole relation had to fit one node.

    **Temporal and decimal keys are in, and were the second-most expensive omission.** A
    `Date`, `Timestamp`, `Time`, `Duration` or `Decimal` column has an order-preserving numeric
    backing (days, ticks, unscaled units), which is what both the sampler and the Rust router
    read — measured directly against `sample_key_grid` + `bucketize`, not inferred. Only
    `Boolean` genuinely raises `NonNumericRangeKey` of the types anyone sorts by.

    It is a function rather than a `frozenset` beside each caller for the reason this module
    exists: every `supports_spilling_*` predicate is answering the same question about the
    same two primitives, and when they each spelled it out they drifted. The global-window
    predicate never grew the type test its sort sibling had, so a `rank()` over a Boolean
    column collected fine and raised a bare Rust `RuntimeError` the moment the same plan was
    streamed.

    **And then they drifted the other way, which is the more expensive direction and the
    harder one to see.** The distributed sort found this function too narrow for a temporal
    key and widened it *at its own call site*
    (`dist.executor._range_partitionable_sort_key`) rather than here, so a distributed
    ``ORDER BY <timestamp>`` worked while the out-of-core sort of the same key declined to
    spill and a global window ordered by it had no distributed path at all — the canonical
    time-series shape, refused by the two paths that exist because the relation does not fit.
    Nothing failed; each predicate simply answered a question it was asked and no test asked
    both. A widening belongs here, where every caller gets it.

    Args:
        dtype: The Arrow type of the leading sort/order key.

    Returns:
        True when both the sampler and the partitioner handle this key type.

    Examples:
        .. doctest::

            >>> import pyarrow as pa
            >>> from batcher.dist.executors.partition_io import range_partitionable
            >>> range_partitionable(pa.int64()), range_partitionable(pa.bool_())
            (True, False)
            >>> range_partitionable(pa.binary()), range_partitionable(pa.binary(10))
            (True, True)
            >>> range_partitionable(pa.timestamp("us")), range_partitionable(pa.decimal128(10, 2))
            (True, True)
    """
    return (
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        # An interval counts as temporal to Arrow and has no order the router can read.
        or (pa.types.is_temporal(dtype) and not pa.types.is_interval(dtype))
        or pa.types.is_decimal(dtype)
        or grid_kind_of(dtype) != "numeric"
    )


def sample_key_grid(
    batches: list[pa.RecordBatch], key_name: str, probs: list[float]
) -> list[float] | list[str] | list[bytes]:
    """Sample the leading sort key's distribution at `probs` — one grid, whatever its type.

    A numeric or temporal key is summarized by the mergeable KLL sketch; a **text or binary**
    key has no numeric sketch, so it is sampled lexically instead — one sampler each, because
    a boundary crosses the FFI as `str` in one case and `bytes` in the other, and one routing
    underneath. Every sort path samples
    through this one function for the reason this module exists: when the out-of-core sort
    re-derived the *bucketing* in NumPy it put the null bucket at the wrong end and silently
    returned unsorted data, and three separate copies of the *sampling* is the same shape of
    mistake waiting to happen — one of them would have kept refusing string keys after the
    others learned to route them.

    Args:
        batches: The mapped rows this sampler is describing.
        key_name: The leading sort key's column name.
        probs: Ascending probabilities to sample the distribution at.

    Returns:
        The sampled values in ascending order, empty when the key is absent or all null.
    """
    if not batches:
        return []
    nat = engine()
    index = batches[0].schema.get_field_index(key_name)
    if index < 0:
        return []
    kind = grid_kind_of(batches[0].schema.field(index).type)
    if kind == "text":
        return nat.column_string_quantiles(key_name, list(batches), list(probs))
    if kind == "binary":
        return nat.column_binary_quantiles(key_name, list(batches), list(probs))
    return nat.column_quantiles([key_name], list(batches), list(probs)).get(key_name, [])


def merge_boundaries(
    grids: list[tuple[list[float], int]] | list[tuple[list[str], int]], workers: int
) -> list[float] | list[str]:
    """Merge per-worker quantile grids into `workers-1` deduplicated range boundaries.

    Each grid is a `(sampled_cdf, row_count)` pair; empty/zero-row grids are dropped. The
    global distribution is the **mixture** of the per-worker ones weighted by how many rows
    each describes, and the evenly spaced split points of that mixture are the boundaries
    (dedup means equal keys never span a boundary). Returns `[]` for a single worker.

    The row count is what makes this a mixture rather than an average, and it is not
    optional. Splits are *not* equal-size in general: the sample pass runs the mapped plan,
    so a pushed-down predicate that keeps 90% of one split and 1% of another leaves their
    post-filter counts orders of magnitude apart. Weighting every worker's samples equally
    then places the boundaries by the *number of splits* on each side rather than the number
    of rows, and one reducer receives most of the data. A string key made it worse than
    unweighted: its sampler caps at `MAX_BOUNDARY_SAMPLE` values, so a 100M-row split and a
    70K-row split contribute 65,536 and 70,000 samples — the smaller split dominating
    outright.

    A **text or binary** key's grid is merged lexicographically instead, which is the same
    construction over a different order: the weighted union of the samples is sorted and cut
    at evenly spaced positions of cumulative weight. `bytes` and `str` both order that way in
    Python and both order that way in the Rust router, so the two share this merge. The grids
    say which they are — a float grid holds floats, a lexical one holds `str` or `bytes` — so
    no caller has to pass a flag that could drift from the data it describes.
    """
    import numpy as np

    kept = [(grid, n) for grid, n in grids if grid and n]
    if not kept:
        return []
    if isinstance(kept[0][0][0], (str, bytes, bytearray)):
        return _merge_lexical_boundaries(kept, workers)
    qs = np.linspace(0, 1, workers + 1)[1:-1]
    if len(qs) == 0:
        return []
    values = np.concatenate([np.asarray(grid, dtype=float) for grid, _ in kept])
    # Each of a worker's samples stands for an equal share of that worker's rows, so the
    # per-sample weight is its split's row count spread across its own grid. This is what
    # makes a short grid over many rows outweigh a long grid over few.
    weights = np.concatenate([np.full(len(grid), n / len(grid), float) for grid, n in kept])
    return np.unique(_weighted_quantile(values, weights, qs)).tolist()


def _weighted_quantile(values, weights, qs):
    """Quantiles of the weighted empirical distribution of `values`.

    Places each sample at the centre of the cumulative-weight interval it accounts for, so a
    uniform weighting reproduces the unweighted quantile this replaced and no boundary is
    biased toward the low end by half a sample.
    """
    import numpy as np

    order = np.argsort(values, kind="stable")
    ordered, ordered_w = values[order], weights[order]
    cumulative = np.cumsum(ordered_w)
    total = cumulative[-1]
    if total <= 0:  # pragma: no cover - every kept grid has a positive row count
        return np.asarray([], dtype=float)
    return np.interp(qs, (cumulative - 0.5 * ordered_w) / total, ordered)


def _merge_lexical_boundaries(grids: list[tuple[list, int]], workers: int) -> list:
    """The lexical counterpart of the numeric merge: sort the weighted union of every
    worker's sample and cut it at `workers-1` evenly spaced positions of cumulative weight.

    Weighted for the reason `merge_boundaries` describes, and by the same per-sample share of
    its split's rows. Lexical order admits no interpolation, so a cut takes the value whose
    weight interval spans the target rather than a point between two values.

    Deduplicated for the same reason the numeric path is: `partition_point(|b| b <= v)`
    routes a value equal to a boundary to the higher bucket, so a repeated boundary would
    leave an empty bucket rather than split equal keys — but dropping it keeps the bucket
    count honest against `n_buckets`.
    """
    if workers < 2:
        return []
    pooled = sorted((value, n / len(grid)) for grid, n in grids for value in grid)
    if not pooled:
        return []
    total = sum(weight for _, weight in pooled)
    cuts: list = []
    index, below = 0, 0.0  # weight of every sample strictly before `index`
    for step in range(1, workers):
        target = step / workers * total
        while index < len(pooled) - 1 and below + pooled[index][1] < target:
            below += pooled[index][1]
            index += 1
        cuts.append(pooled[index][0])
    return sorted(set(cuts))


def bucketize(
    batches: list[pa.RecordBatch],
    key_name: str,
    boundaries: list[float],
    n_buckets: int,
    nulls_first: bool,
    descending: bool,
) -> list[list[pa.RecordBatch]]:
    """Split `batches` into `n_buckets` lists by the leading key's `boundaries`.

    Bucket `b` holds keys in the `b`-th open interval of `boundaries`, so the buckets
    are globally ordered and equal keys never span a boundary
    (`searchsorted(side="right")` keeps equal keys in one bucket). Nulls go to whichever
    end the caller's final concatenation places first/last: for a descending sort the
    driver concatenates buckets high→low, so the "front" bucket is `n_buckets-1` (else
    `0`); nulls land in the front bucket when `nulls_first`, else the opposite end —
    matching single-node null ordering exactly. Boundary precision affects only balance,
    never the result.

    The per-row bucketing + scatter runs in the Rust data plane
    (`nat.range_partition_batches`, the range counterpart of the hash
    `partition_batches`), so this stays off the per-row Python hot path.
    """
    if not batches:
        return [[] for _ in range(n_buckets)]
    nat = engine()
    key_index = batches[0].schema.get_field_index(key_name)
    # A text or binary key routes by byte-lexical comparison and a numeric one by `f64`. The
    # KEY COLUMN decides, not the boundary list: a split whose key is entirely null samples an
    # empty grid, and an empty list of boundaries cannot say which partitioner it belongs
    # to. Routing a text key through the numeric one would order "12" before "9" and
    # disagree with the single-node sort.
    kind = grid_kind_of(batches[0].schema.field(key_index).type)
    if kind == "text":
        router = nat.range_partition_batches_str
    elif kind == "binary":
        router = nat.range_partition_batches_binary
    else:
        router = nat.range_partition_batches
    return router(list(batches), key_index, list(boundaries), n_buckets, nulls_first, descending)


# A hot value is worth splitting once its bucket carries this many times the mean. Below
# 2x the imbalance is cheaper than the extra reducers, and the split is not free: it adds
# `subs - 1` buckets to the shuffle and forces a boundary the sample did not ask for.
_HOT_SPLIT_OVERLOAD = 2.0
# Cap on how many sub-buckets one value is spread across, matching `dist/skew.py`'s salt
# ceiling and bounded for the same reason: past this the fan-out costs more in stream count
# than the levelling is worth.
_MAX_HOT_SUBS = 64


def hot_key_share(grids) -> tuple[float, float] | None:
    """The most frequent sampled key and its share of the rows, or `None` if the sample is
    string-typed, empty, or shows no value repeating.

    The grids are already in hand — they are the quantile samples the boundaries are cut
    from — so this is a count over a few hundred numbers rather than a pass over the data.
    A value holding share `f` occupies `f` of the sampled positions in expectation, which is
    exactly what the caller needs to size the split.

    Every key family, because every one of them has a successor to isolate the hot value
    against — see [`isolate_hot_value`]. This used to say "numeric keys only. A text or binary
    key has no cheap successor", and that was simply wrong: a byte key's immediate successor is
    the value with a `\x00` appended, which is *exact* where the float path's `nextafter` is
    merely the nearest representable. Declining meant a skewed `ORDER BY` over a string or
    binary key stopped scaling with the cluster — the failure this whole mechanism exists to
    prevent, on the key types most likely to be skewed.

    Args:
        grids: The `(sampled_values, row_count)` pairs the samplers returned.

    Returns:
        `(value, share)` for the most frequent sampled value, or `None`.
    """
    import numpy as np

    kept = [(g, n) for g, n in grids if g and n]
    if not kept:
        return None
    if isinstance(kept[0][0][0], (str, bytes, bytearray)):
        return _lexical_hot_share(kept)
    values = np.concatenate([np.asarray(g, dtype=float) for g, _ in kept])
    weights = np.concatenate([np.full(len(g), n / len(g), float) for g, n in kept])
    finite = np.isfinite(values)
    if not finite.any():
        return None
    values, weights = values[finite], weights[finite]
    uniq, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    total = mass.sum()
    if total <= 0:
        return None
    i = int(mass.argmax())
    return float(uniq[i]), float(mass[i] / total)


def _lexical_hot_share(kept: list[tuple[list, int]]) -> tuple[object, float] | None:
    """[`hot_key_share`] for a `str`/`bytes` grid: the heaviest sampled value and its share.

    The same weighting the numeric path uses — each of a worker's samples stands for an equal
    share of that worker's rows — counted with a dict rather than `np.unique`, because these
    values are not numbers and casting them to any would destroy the ordering the grid exists
    to describe. `None` when nothing repeats, which is the sampler saying it saw no dominant
    value.
    """
    mass: dict[object, float] = {}
    for grid, n in kept:
        per_sample = n / len(grid)
        for value in grid:
            key = bytes(value) if isinstance(value, bytearray) else value
            mass[key] = mass.get(key, 0.0) + per_sample
    total = sum(mass.values())
    if total <= 0:
        return None
    hot = max(mass, key=lambda k: mass[k])
    return hot, mass[hot] / total


def isolate_hot_value(boundaries: list, hot) -> tuple[list, int]:
    """Add the two boundaries that put `hot` in a bucket of its own, and say which bucket.

    `bucketize` sends a key to `#{b in boundaries : b <= key}`, so a bucket spans
    `[B[i-1], B[i])`. Giving `hot` a bucket containing nothing else therefore needs `hot`
    itself as a boundary and the **immediate successor** of `hot` as the one after.

    What that successor is depends on the key family, and both are exact:

    * **Numeric** — `nextafter(hot, inf)`, the next representable double. `hot + 1` would be
      wrong for a float; `nextafter` is also still correct for an integer key, where every
      other key is at least a whole unit away and so lands beyond it.
    * **Text and binary** — `hot` with a `\x00` appended. Nothing sorts between them: a value
      above `hot` either has `hot` as a proper prefix, in which case its next byte is at least
      `\x00` so it is at or above `hot + \x00`, or it differs inside `hot`'s own bytes, in
      which case it is above both. This is not an approximation of a successor the way
      `nextafter` is a nearest-representable one — it *is* the successor, exactly.

    Args:
        boundaries: The merged, ascending, deduplicated boundaries.
        hot: The value to isolate, of the same family as `boundaries`.

    Returns:
        `(boundaries, hot_bucket)` — the new boundary list and the index of the bucket that
        now holds exactly `hot`.
    """
    if isinstance(hot, (bytes, bytearray)):
        hot = bytes(hot)
        above = hot + b"\x00"
    elif isinstance(hot, str):
        above = hot + "\x00"
    else:
        import numpy as np

        hot = float(hot)
        above = float(np.nextafter(hot, np.inf))
        boundaries = [float(b) for b in boundaries]
    widened = sorted({*boundaries, hot, above})
    return widened, widened.index(hot) + 1


def hot_sub_bucket(mapper_id: int, n_mappers: int, subs: int, descending: bool) -> int:
    """Which sub-bucket of a split hot value this mapper's rows belong in.

    Contiguous by mapper rather than round-robin, so the driver's ordered concatenation of
    the sub-buckets reads them in mapper order. That matters because every row in these
    sub-buckets ties on the sort key, and the order ties come out in is part of what a
    distributed sort has to reproduce from the single-node one.

    A descending sort needs the layout **reversed**, and the reason is that only one of the
    two orderings flips. The driver walks the buckets high to low, so the last sub-bucket is
    emitted first; but the engine's sort is *stable in both directions* — ties keep their
    input order whether the sort is ascending or descending (checked directly: sorting five
    equal keys descending returns them in input order). So the rows inside a sub-bucket stay
    in mapper order either way, and mapper 0 has to be placed in the sub-bucket the driver
    reads first. Getting this backwards is invisible to any assertion on keys or on the row
    multiset — both are unchanged — and shows up only as the payload arriving in the wrong
    order.

    Args:
        mapper_id: This mapper's index.
        n_mappers: How many mappers the shuffle has.
        subs: How many sub-buckets the hot value is spread across.
        descending: Whether the driver concatenates buckets high to low.

    Returns:
        The sub-bucket offset, in `[0, subs)`.
    """
    j = min(subs - 1, mapper_id * subs // max(1, n_mappers))
    return (subs - 1 - j) if descending else j


def split_hot_bucket(parts: list, hot_bucket: int, subs: int, sub: int) -> list:
    """Expand `parts` so the hot bucket occupies `subs` physical buckets, this mapper
    contributing only to `sub`.

    Buckets below the hot one keep their index and buckets above it shift up by `subs - 1`,
    so the physical order is still the key order and the driver concatenates it unchanged.

    Args:
        parts: The logical buckets `bucketize` produced.
        hot_bucket: Index of the bucket holding only the hot value.
        subs: How many physical buckets that logical bucket becomes.
        sub: Which of them this mapper writes to; the rest get nothing from it.

    Returns:
        The physical bucket list, `len(parts) + subs - 1` long.
    """
    out: list = list(parts[:hot_bucket])
    out.extend(parts[hot_bucket] if j == sub else [] for j in range(subs))
    out.extend(parts[hot_bucket + 1 :])
    return out


# Every integer up to here has a double of its own; past it, neighbours share one.
_EXACT_INTEGER_LIMIT = 2**53
# Decimal digits a double always tells apart.
_EXACT_DECIMAL_DIGITS = 15


def _isolates_exactly(hot: object, key_type: pa.DataType | None) -> bool:
    """Whether a bucket isolating `hot` can hold no other key.

    Numeric keys are sampled and routed as doubles. Above 2**53 several integers share one, so
    a run of distinct ids or nanosecond timestamps looks like a single dominant value. Dividing
    that bucket as if its rows tied returned them out of order.
    """
    if isinstance(hot, (str, bytes, bytearray)):
        return True
    if key_type is None:
        return False
    if pa.types.is_floating(key_type):
        return True
    if pa.types.is_decimal(key_type):
        return key_type.precision <= _EXACT_DECIMAL_DIGITS
    return abs(hot) < _EXACT_INTEGER_LIMIT


def plan_hot_split(
    grids,
    boundaries: list,
    n_buckets: int,
    nulls_first: bool,
    descending: bool,
    *,
    key_type: pa.DataType | None,
    by_next_key: bool = False,
):
    """Decide whether one dominant key should be spread across several buckets, and how.

    A range partition must keep equal keys together, because the result is the ordered
    concatenation of the buckets — so a value holding share `f` of the rows pins `f·N` of
    them on one reducer *however wide the shuffle is*. That is not a slow query, it is a
    query that stops scaling: measured on 600,000 rows with 40% on one key, the busiest
    bucket held ~244,000 rows at 4, 8, 16 and 32 buckets alike, while the even share fell
    from 150,000 to 18,750 — an overload of 1.6x rising to 13x purely by adding workers.

    The way out is that those rows all *tie*. Give the hot value a bucket of its own
    (`isolate_hot_value`), then let each mapper write its share of that bucket to a
    different physical sub-bucket, assigned contiguously by mapper id
    (`hot_sub_bucket`) so concatenating the sub-buckets in order still reproduces mapper
    order. Nothing about the relation changes: the same rows come back, in the same key
    order, with ties in the same order as before.

    **That argument holds only when the leading key is the whole sort key.** Rows sharing the
    hot value tie on the *leading* key; they do not necessarily tie on the sort. Concatenated in
    mapper order, rows a secondary key would have ordered come back in mapper order instead,
    which mis-sorts the relation: TPC-H q7 (`ORDER BY supp_nation, cust_nation, l_year`)
    returned `(GERMANY, FRANCE, 1996)` before `(GERMANY, FRANCE, 1995)`. So a sort with more
    keys passes `by_next_key`, and its caller divides the hot bucket by the second key instead
    of by mapper (`sort_split.plan_sort_split`).

    **It also needs the bucket to hold one value and not several that round to it.** See
    `_isolates_exactly`; a key type that cannot promise that is declined, however skewed.

    Declined for a **descending** sort divided by mapper (see the comment on that branch — the
    layout is not yet right on the Flight reduce), on a key whose boundaries carry a NaN (no
    total order to isolate a value within), and when the hot value would share its bucket with
    the nulls, which the caller routes to whichever end its concatenation puts first —
    splitting that bucket would scatter the nulls through the result.

    Args:
        grids: The `(sampled_values, row_count)` pairs the samplers returned.
        boundaries: The merged boundaries the cut would otherwise use.
        n_buckets: The bucket count the caller sized the shuffle for.
        nulls_first: Whether nulls sort before non-nulls.
        descending: Whether the driver concatenates buckets high to low.
        key_type: The leading key's Arrow type, or None when it is not known.
        by_next_key: Whether the caller divides the hot bucket by the sort's second key.

    Returns:
        `(boundaries, logical_buckets, hot_bucket, subs)`, or `None` to partition as usual.
        The caller passes `logical_buckets` to `bucketize` and reduces over
        `logical_buckets + subs - 1` physical buckets.
    """
    import math

    # Ascending only, and this is a real limitation rather than an oversight. A descending
    # sort has the driver read the buckets high to low while the engine's sort keeps ties in
    # input order either way, so the sub-buckets have to be laid out backwards — and laid out
    # backwards the Flight reduce still returns the hot value's rows in an order the unsplit
    # shuffle does not, which `test_diff_distributed_operator_matrix` catches and this author
    # could not explain. The disk path agrees under the same test; a split that were correct
    # on one transport and not the other would be worse than none. So a descending sort keeps
    # the unsplit partition and pays the imbalance, which costs time and never an answer.
    #
    # Dividing by the next key has no such ties to lay out: rows equal on both keys share a
    # bucket, in the order the unsplit shuffle gives them.
    if descending and not by_next_key:
        return None
    hot = hot_key_share(grids)
    if hot is None or not _isolates_exactly(hot[0], key_type):
        return None
    if hot[1] * max(1, n_buckets) < _HOT_SPLIT_OVERLOAD:
        return None
    # Decline on a key that carries NaN. Isolation has to re-sort the boundary list to place
    # the hot value, and NaN has no total order — every comparison against it is false, so
    # `sorted` returns a list whose arrangement depends on the input order rather than on
    # the values. `bucketize` then routes rows by `searchsorted` against a sequence that is
    # not the one it assumes, and rows land in the wrong bucket: the sort comes back with
    # the right keys in the right order and the payload of some ties rearranged, which is
    # exactly the kind of wrongness a key or multiset assertion cannot see. Skew tolerance
    # is a balance optimization and correctness outranks it, so a NaN-bearing key keeps the
    # unsplit partition.
    # `math.isfinite` is a question about numbers, and a lexical boundary is not one — asking
    # it of `bytes` raises. A byte or text key has no NaN to be unordered by, so it needs no
    # guard here; `sorted` over such boundaries is a total order by construction.
    numeric = bool(boundaries) and not isinstance(boundaries[0], (str, bytes, bytearray))
    if numeric and not all(math.isfinite(b) for b in boundaries):
        return None
    value, share = hot
    widened, hot_bucket = isolate_hot_value(list(boundaries), value)
    logical = max(n_buckets, len(widened) + 1)
    front = logical - 1 if descending else 0
    null_bucket = front if nulls_first else (logical - 1 - front)
    if hot_bucket == null_bucket:
        return None
    subs = max(2, min(_MAX_HOT_SUBS, math.ceil(share * logical)))
    return widened, logical, hot_bucket, subs
