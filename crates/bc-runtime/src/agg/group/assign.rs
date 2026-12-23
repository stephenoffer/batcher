//! Assign each row of a batch a dense group id — the per-morsel hot path of every hash
//! aggregate, `DISTINCT`, and partitioned window.
//!
//! Typed fast paths avoid arrow's `RowConverter` (a per-row encode + allocation) wherever
//! the key can be hashed and compared in its native representation, and a **dense
//! direct-map** path drops the hash entirely when the key's value range is small.

use arrow::array::{
    Array, ArrayRef, AsArray, GenericBinaryArray, GenericByteArray, GenericStringArray, Int64Array,
    UInt32Array,
};
use arrow::datatypes::{
    ArrowNativeType, ArrowPrimitiveType, BinaryType, Float64Type, Int16Type, Int32Type, Int64Type,
    Int8Type, LargeBinaryType, LargeUtf8Type, UInt16Type, UInt32Type, UInt64Type, UInt8Type,
    Utf8Type,
};
use arrow::row::{RowConverter, SortField};
use hashbrown::hash_table::Entry;
use hashbrown::HashTable;
use std::sync::Arc;

use super::short_key::pack_short_bytes;
use crate::error::RuntimeError;
use crate::keys::canon_f64;

/// The output group columns: each key column `take`n at its groups' first-seen rows — or
/// handed back untouched when every row is already its own group.
///
/// `reps` is **strictly increasing**: group ids are handed out in first-seen row order, so
/// group `g + 1` was first seen after group `g`. Every entry is therefore a distinct row
/// index below `num_rows`, and `reps.len() == num_rows` forces `reps` to be exactly
/// `0..num_rows` — an identity permutation whose `take` copies each column only to
/// reproduce it.
///
/// That is not a corner case. It is precisely the near-unique key the partitioned aggregate
/// exists to serve, where the group count equals the row count: H2O `groupby` q10 groups by
/// all six id columns, 10 M groups over 10 M rows, and three of those six are strings. Before
/// this, such a query gathered every key column **twice** — once to build the partition and
/// again here — and the second gather produced a column equal, element for element, to the
/// one it read. The arrays returned may be slices where `take` would have returned fresh
/// buffers; that is invisible to every consumer, which reads them through `Array`.
pub(crate) fn group_columns(
    keys: &[ArrayRef],
    reps: Vec<u32>,
    num_rows: usize,
) -> Result<Vec<ArrayRef>, RuntimeError> {
    // The identity short-circuit below is only sound because `reps` is strictly increasing and
    // bounded by `num_rows` — that is what makes `reps.len() == num_rows` imply `0..num_rows`.
    // An assigner that handed ids out in some other order would take the short-circuit and
    // return the *ungathered* key columns: right length, wrong rows, no error. Checked here
    // rather than trusted, because every producer of a packed key reimplements the loop.
    debug_assert!(
        reps.windows(2).all(|w| w[0] < w[1]),
        "group representatives must be strictly increasing (first-seen row order)"
    );
    debug_assert!(
        reps.last().is_none_or(|&r| (r as usize) < num_rows),
        "a group representative must be a row of this batch"
    );
    if reps.len() == num_rows {
        return Ok(keys.to_vec());
    }
    let reps_arr = UInt32Array::from(reps);
    Ok(keys
        .iter()
        .map(|a| arrow::compute::take(a, &reps_arr, None))
        .collect::<Result<Vec<_>, _>>()?)
}

/// Assign each row a dense group id, returning the ids, the group count, and the
/// distinct group-key columns (in first-seen order).
pub(crate) fn assign_groups(
    group_keys: &[ArrayRef],
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    if group_keys.is_empty() {
        // Global aggregate: a single group over all rows.
        return Ok((vec![0; num_rows], 1, Vec::new()));
    }
    // A key of several columns, any of them dictionary-typed, groups on that column's codes
    // (`codes`); a single dictionary key has its own path below.
    if group_keys.len() > 1 {
        if let Some((coded, values)) = super::codes::encode(group_keys)? {
            let (ids, groups, columns) = assign_groups(&coded, num_rows)?;
            return Ok((ids, groups, super::codes::decode(columns, &values)?));
        }
    }
    // Sorted-key short-circuit, tried before any hash path because it replaces hashing
    // outright: when equal keys are adjacent, a row's group is decided by comparing it with
    // its predecessor, so there is no table to build and no probe to pay. It is attempted on
    // every aggregate rather than gated on a planner flag, because it *establishes* the
    // ordering (see `runs`) instead of trusting a `sorted_by` declaration that nothing
    // enforces on write — and unordered input declines within a few comparisons. A key that
    // comes in long runs without being sorted (an `unpivot`'s `variable`) is served here too,
    // hashing one row per run. The ids and first-seen representatives are identical to the
    // hash paths below, so this is a pure short-circuit.
    if let Some(assigned) = super::runs::assign_groups_runs(group_keys, num_rows)? {
        return Ok(assigned);
    }
    // Fast path: a single integer key column hashes its native values directly,
    // skipping the RowConverter encoding pass (a per-row allocation + copy) that the
    // general path needs for multi-column / variable-length / float keys. Integers are
    // exact under raw hashing — floats (NaN, ±0.0) and strings keep the RowConverter,
    // which imposes a correct total order. This is the common GROUP BY <int id> case.
    if group_keys.len() == 1 {
        use arrow::datatypes::DataType;
        let arr = &group_keys[0];
        match arr.data_type() {
            DataType::Int8 => return assign_groups_int::<Int8Type>(arr, num_rows),
            DataType::Int16 => return assign_groups_int::<Int16Type>(arr, num_rows),
            DataType::Int32 => return assign_groups_int::<Int32Type>(arr, num_rows),
            DataType::Int64 => return assign_groups_int::<Int64Type>(arr, num_rows),
            DataType::UInt8 => return assign_groups_int::<UInt8Type>(arr, num_rows),
            DataType::UInt16 => return assign_groups_int::<UInt16Type>(arr, num_rows),
            DataType::UInt32 => return assign_groups_int::<UInt32Type>(arr, num_rows),
            DataType::UInt64 => return assign_groups_int::<UInt64Type>(arr, num_rows),
            // String/binary keys hash their bytes directly, the same win as the integer
            // path — a `GROUP BY <status/category/region>` is exactly this shape.
            DataType::Utf8 => return assign_groups_bytes::<Utf8Type>(arr, num_rows),
            DataType::LargeUtf8 => return assign_groups_bytes::<LargeUtf8Type>(arr, num_rows),
            DataType::Binary => return assign_groups_bytes::<BinaryType>(arr, num_rows),
            DataType::LargeBinary => return assign_groups_bytes::<LargeBinaryType>(arr, num_rows),
            // Float keys group on their canonical bits (all NaNs one group, -0.0 == 0.0),
            // matching SQL/DuckDB — and hash those bits directly instead of paying the
            // RowConverter's per-row float encode. Nullable falls through to the RowConverter
            // (which coalesces nulls into one group); the fast path is null-free only.
            DataType::Float64 if arr.null_count() == 0 => return assign_groups_f64(arr, num_rows),
            // A dictionary-encoded key groups on its integer *codes*, not its (repeated)
            // values — the whole point of the encoding. Without this it falls through to the
            // RowConverter path and is ~7x SLOWER than the same column decoded, so a dictionary
            // is a net loss; this makes it the fast path (canonical dicts; else it falls back
            // to decoding). One reaches here from a Parquet scan that keeps a group-key-only string
            // column encoded (`bc_interp::dictionary_group_keys`); the FFI boundary decodes the rest.
            DataType::Dictionary(_, _) => return assign_groups_dict(arr, num_rows),
            _ => {}
        }
    }
    // Multi-column all-`Int64` fast path: a composite integer key (e.g. DISTINCT
    // `(l_orderkey, l_suppkey)`, or GROUP BY on two id columns) hashes/compares the
    // raw values directly, skipping the `RowConverter` per-row encode + copy the
    // general path runs. Narrow ints normalize to `Int64` at the FFI boundary, so this
    // is the common composite-int-key shape. Gated to null-free columns; a nullable key
    // keeps the `RowConverter` oracle (which encodes nulls with correct SQL grouping).
    // The group ids and first-seen representative columns are identical to that oracle,
    // so this is a pure performance short-circuit.
    if group_keys.len() >= 2
        && group_keys
            .iter()
            .all(|a| a.data_type() == &arrow::datatypes::DataType::Int64 && a.null_count() == 0)
    {
        let cols: Vec<&Int64Array> = group_keys
            .iter()
            .map(|a| a.as_primitive::<Int64Type>())
            .collect();
        return assign_groups_int64_multi(&cols, group_keys, num_rows);
    }
    // Multi-column mixed Int64 / string / binary fast path: hash and compare the raw
    // column values directly, skipping the `RowConverter` per-row encode + allocation the
    // general path runs over every row — the dominant cost of a multi-string GROUP BY /
    // DISTINCT at scale (e.g. `GROUP BY l_returnflag, l_linestatus` over 60M rows, where
    // the single-key byte path already wins but the two-key RowConverter path does not).
    // Gated to null-free columns of these types; anything else (floats, temporals, nested,
    // or a nullable key) keeps the row-encoded oracle. Equal rows hash equally and the
    // element-wise equality check is exact, so the group ids and first-seen representative
    // columns are identical to that oracle — a pure performance short-circuit.
    if group_keys.len() >= 2 && group_keys.iter().all(is_raw_multikey_col) {
        // All-single-byte fast path: when every key column is a null-free length-1 byte string
        // (the two hottest composite TPC-H group keys — `GROUP BY l_returnflag, l_linestatus`),
        // pack one byte per column into a `u64` with *no* length tags (all lengths are 1, so the
        // bytes alone are injective) and group on the integer. Tight packing keeps the value
        // range small, so `int_group_ids` takes the dense direct-map — no hashing, no probe. The
        // group ids and reps are identical to the packed/hash oracle (distinct byte tuples map to
        // distinct `u64`s). Up to 8 columns fit; anything wider or longer keeps the paths below.
        if group_keys.len() <= 8 {
            if let Some((ids, reps)) = bytes1_multi_group_ids(group_keys, num_rows) {
                let num_groups = reps.len();
                let group_columns = group_columns(group_keys, reps, num_rows)?;
                return Ok((ids, num_groups, group_columns));
            }
        }
        // RANK EACH BYTE COLUMN TO A DENSE CODE, then group the codes as integers.
        //
        // A *single* short string key already routes to `int_group_ids`' dense direct map and
        // is the fastest grouping path there is — measured on 10 M rows over 100 distinct
        // 5-char values, `GROUP BY s` runs in 8.6 ms against DuckDB's 10.0. Add a second
        // string column and the key leaves that world entirely: it packs into a `u128` and
        // hashes, at 41.7 ms against DuckDB's 18.1. The two columns together hold 10,000
        // combinations — an index, not a hash table.
        //
        // Ranking recovers the integer world instead of building a better hash: each column's
        // distinct values are numbered in first-seen order, which is *injective*, so two rows
        // share a code tuple exactly when they share a value tuple. The ranked columns are
        // then handed to the ordinary `Int64` multi-key grouper, which takes its own dense
        // mixed-radix map when the product of the cardinalities fits the budget and its hash
        // path when it does not — and even that path is cheaper on `i64`s than on byte slices.
        //
        // Declines cost a bounded scan: ranking abandons a column once it passes
        // `RANK_MAX_DISTINCT`, so a high-cardinality key pays about that many rows of hashing
        // and then takes the packed path below exactly as before.
        if let Some(ranked) = ranked_byte_columns(group_keys, num_rows) {
            let cols: Vec<&Int64Array> = ranked
                .iter()
                .map(|a| a.as_primitive::<Int64Type>())
                .collect();
            return assign_groups_int64_multi(&cols, group_keys, num_rows);
        }
        // Packed fixed-width fast path: when the whole composite key fits in 16 bytes (short
        // strings + `Int64`s — e.g. `GROUP BY l_returnflag, l_linestatus`, two 1-char keys),
        // pack each row into one `u128` and hash/compare *that* single value. It replaces the
        // per-row hasher object + per-column `hash_into`/`eq_at` (which re-reads the rep row's
        // columns through their offset buffers) with one register-width key — ~1.3x on the
        // measured 60M-row two-key group-by. Distinct composite keys map to distinct packed
        // values (a length tag per string column keeps a shorter value from aliasing a padded
        // longer one, and fixed per-column slots keep columns from bleeding into each other),
        // so the group ids and representative columns are identical to `assign_groups_multi_raw`
        // — a pure short-circuit. Anything wider keeps the general raw path.
        if let Some(layout) = packed_layout(group_keys) {
            let total: usize = layout.iter().sum();
            if total <= 16 {
                return assign_groups_packed(group_keys, &layout, num_rows);
            }
            // Wider than a `u128` but still bounded: pack into a fixed-stride byte row and
            // group on that. Same injectivity argument as the `u128` path, same result — it
            // is only the key's storage that differs (a slice rather than a register).
            return assign_groups_packed_wide(group_keys, &layout, total, num_rows);
        }
        return assign_groups_multi_raw(group_keys, num_rows);
    }
    // Nullable composite `Int64` / string key: every raw fast path above is gated on null-free
    // columns, so one NULL anywhere in `i_brand` sent TPC-DS q47's six-column GROUP BY (and the
    // window partitioned on the same keys) down the row encoder below, which was the query's
    // single hottest kernel. `nullable_codes` rewrites each nullable column as integers that
    // keep NULL its own value, so the integer grouper handles it exactly as a null-free key.
    if group_keys.len() >= 2 {
        if let Some(coded) = nullable_codes(group_keys, num_rows) {
            let cols: Vec<&Int64Array> = coded
                .iter()
                .map(|a| a.as_primitive::<Int64Type>())
                .collect();
            return assign_groups_int64_multi(&cols, group_keys, num_rows);
        }
    }
    // The general (row-encoded) path. Canonicalize float keys FIRST: arrow's row encoding is
    // NOT canonical for floats — it maps `-0.0` and `0.0` to different bytes — so without this
    // a *nullable* float key (which is exactly what falls through to here; the null-free float
    // fast path above already canonicalizes) would split the two zeros into two groups, while
    // SQL and DuckDB treat them as one. The encoded rows are used only for hashing/equality;
    // the group's output value is `take`n from the ORIGINAL column below, so the canonical form
    // decides *identity* without changing the representative the query returns.
    let canon = crate::keys::canonicalize_float_keys(group_keys);
    let encode_keys: &[ArrayRef] = canon.as_deref().unwrap_or(group_keys);
    let fields: Vec<SortField> = encode_keys
        .iter()
        .map(|a| SortField::new(a.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;
    let rows = converter.convert_columns(encode_keys)?;

    // Group via a raw hash table keyed by *row index* — we store only the
    // first-seen row of each group and compare encoded rows directly, avoiding
    // the per-row owned-key allocation an `IndexMap<OwnedRow, _>` would incur.
    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    let mut table: HashTable<u32> = HashTable::with_capacity(group_table_capacity(num_rows));
    let mut reps: Vec<u32> = Vec::new(); // group_id -> first-seen row index
    let mut group_ids = Vec::with_capacity(num_rows);
    let mut probe = GroupGrowth::new(num_rows);

    for i in 0..num_rows {
        let row_i = rows.row(i);
        let hash = state.hash_one(row_i);
        let gid = match table.entry(
            hash,
            |&g| rows.row(reps[g as usize] as usize) == row_i,
            |&g| state.hash_one(rows.row(reps[g as usize] as usize)),
        ) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                e.insert(gid);
                gid
            }
        };
        group_ids.push(gid);
        if let Some(extra) = probe.extra_capacity(i, reps.len()) {
            reps.reserve(extra);
            table.reserve(extra, |&g| {
                state.hash_one(rows.row(reps[g as usize] as usize))
            });
        }
    }

    let num_groups = reps.len();
    // `take` the first-seen row of each group from the ORIGINAL key columns rather than decoding
    // the encoded rows. Decoding would hand back the *canonical* float (`0.0` for a group first
    // seen as `-0.0`), whereas every other grouping path here returns the first-seen value — and
    // so does DuckDB. Taking from the source keeps the paths identical and skips a decode.
    let group_columns = group_columns(group_keys, reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Single-integer-key `assign_groups`: hash the native values directly (no row
/// encoding). Nulls form one group (SQL semantics); the output key column is the
/// representative rows `take`n from the input, so type and the null carry through.
/// Rows-to-span ratio and absolute cap for the dense direct-map grouping path.
///
/// The map is `span` × `u32`, so the cap bounds it at 4 MiB; the ratio keeps the
/// zero-fill (and the map's cache footprint) proportional to the morsel it groups, so a
/// sparse key like `{0, 1<<20}` never buys a huge map to hold two groups.
pub(crate) const DENSE_SPAN_ROW_FACTOR: usize = 4;
pub(crate) const DENSE_SPAN_MAX: usize = 1 << 20;

/// `(min, span)` when `a`'s value range is dense enough to group by direct indexing,
/// else `None`. Costs one linear min/max pass, which is cheap next to the hash probe it
/// replaces (and is skipped entirely for a nullable key).
/// The dense-map budget for `n` rows: keeps the map's zero-fill and cache footprint
/// proportional to the input, and bounded at 4 MiB of `u32` slots.
pub(crate) fn dense_budget(n: usize) -> usize {
    n.saturating_mul(DENSE_SPAN_ROW_FACTOR)
        .clamp(1024, DENSE_SPAN_MAX)
}

/// One-shot capacity extrapolation for a whole-relation group table.
///
/// [`group_table_capacity`] deliberately starts the table small, because an analytical
/// `GROUP BY` is usually low-cardinality and sizing at `num_rows` wastes an allocation
/// orders of magnitude too large. That is the right call for the common shape and the
/// wrong one for the opposite extreme: a near-unique key reaches the cap and then pays a
/// *doubling cascade*, rehashing every entry each time. Pre-sizing removes that cascade and
/// measured **about 5%** on the H2O db-benchmark's `GROUP BY id1..id6` (10 M groups over
/// 10 M rows).
///
/// That figure is deliberately modest, and the way it was arrived at is the point. The
/// first measurement of this change read **-34%** (1,725 ms against 1,145 ms), taken by
/// comparing two whole benchmark runs. It was wrong: this box runs several agent sessions
/// concurrently, and a controlled A/B that interleaved the two binaries run-by-run put the
/// real effect near 5%. Do not restore the larger number, and do not measure a change here
/// by comparing separate runs — on this hardware that method cannot resolve anything below
/// roughly 30%.
///
/// Rather than pick a constant that has to be wrong at one end, this *measures the input*.
/// Once the table has filled its initial capacity, the groups-per-row density seen so far
/// is a sound estimator of the density of the rest, so the final group count extrapolates
/// to `groups_so_far / rows_so_far * num_rows`. One `reserve` to that figure replaces the
/// whole cascade.
///
/// Why this is safe at both ends:
///
/// * A low-cardinality key never reaches the initial capacity, so `extra_capacity` never
///   fires and the tuned behaviour above is untouched — including the per-morsel calls,
///   whose `num_rows` is already an exact bound.
/// * The estimate is only a hint. Capacity changes no group id, no first-seen order, and
///   no output column, which is what lets it be chosen by measurement.
/// * It fires **once**. A pathological key whose density collapses later falls back to the
///   ordinary doubling it would have had anyway, and never re-extrapolates from a stale
///   ratio.
///
/// This is deliberately a runtime measurement rather than a planner hint. It needs no
/// cardinality estimate, so it works identically for a streaming morsel, a distributed
/// partition, and a source the optimizer has never seen — the shapes where an estimate is
/// least likely to exist.
struct GroupGrowth {
    num_rows: usize,
    trigger: usize,
    fired: bool,
}

impl GroupGrowth {
    fn new(num_rows: usize) -> Self {
        Self {
            num_rows,
            // The point the initial allocation runs out; below it there is nothing to fix.
            trigger: group_table_capacity(num_rows),
            fired: false,
        }
    }

    /// Extra slots to reserve now, or `None` while the initial capacity still suffices.
    ///
    /// Args:
    ///     row: Index of the row just assigned.
    ///     groups: Distinct groups seen so far.
    fn extra_capacity(&mut self, row: usize, groups: usize) -> Option<usize> {
        if self.fired || groups < self.trigger {
            return None;
        }
        self.fired = true;
        let rows_seen = row + 1;
        // Density is groups/row over the prefix; project it across the whole relation and
        // reserve the shortfall. Bounded by `num_rows`, which no key can exceed.
        let projected =
            (groups as u128 * self.num_rows as u128 / rows_seen.max(1) as u128) as usize;
        projected.min(self.num_rows).checked_sub(groups)
    }
}

/// Ceiling on a group table's *initial* capacity. See [`group_table_capacity`].
///
/// Four morsels' worth of rows (`bc_arrow`'s morsel is 16,384). That placement is the whole
/// point: every per-morsel call sizes at its exact row count, unchanged, while only the
/// whole-relation calls — where `num_rows` is a wildly pessimistic proxy for the group
/// count — are bounded.
const GROUP_TABLE_INITIAL_CAP: usize = 4 * 16_384;

// Enforced at compile time rather than by a test: a cap at or below the morsel size would put
// *every* per-morsel call into a rehash cascade, which is a silent 1.8x throughput loss and not
// a wrong answer, so nothing else would catch it.
const _: () = assert!(
    GROUP_TABLE_INITIAL_CAP >= 16_384,
    "the group-table cap must stay above bc-arrow's morsel size"
);

/// Initial capacity for a group table over `num_rows` input rows.
///
/// The table holds one entry per distinct **group**, not per row, and an analytical
/// `GROUP BY` is overwhelmingly low-cardinality against its input — `l_returnflag` has
/// three groups over six million rows. Sizing at `num_rows` allocates a control array
/// orders of magnitude larger than the live set, and that costs twice: the allocation and
/// its zero-fill, and then a probe pattern scattered across a region far past L2 rather
/// than a compact table that stays resident. Capping it measured **2.6x** on a single
/// 6M-row `GROUP BY` over a 50,000-group string key (345 ms -> 133 ms), and left the
/// per-morsel path unchanged.
///
/// The cap sits *above* the morsel size deliberately. A per-morsel call sees
/// `num_rows <= 16,384` and is sized exactly as before, because for a small batch the row
/// count is a *good* group-count bound and starting under it forces a rehash cascade — at
/// a 4,096 cap the high-cardinality per-morsel path measured 1.8x SLOWER. Only the
/// whole-relation callers, where the two counts diverge by orders of magnitude, are
/// bounded; they pay at most a few doublings, each rehashing only the entries that already
/// exist.
///
/// Capacity is a pure allocation hint: group ids, first-seen order, and every produced
/// column are identical at any value, which is what lets this be tuned by measurement alone.
fn group_table_capacity(num_rows: usize) -> usize {
    num_rows.clamp(1, GROUP_TABLE_INITIAL_CAP)
}

fn dense_span<T>(a: &arrow::array::PrimitiveArray<T>, num_rows: usize) -> Option<(isize, usize)>
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd,
{
    let mut lo = a.value(0);
    let mut hi = lo;
    for i in 1..num_rows {
        let v = a.value(i);
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    // `to_isize` refuses a `u64` past `isize::MAX`, and `checked_sub` a range that
    // overflows — both fall back to the hash path rather than wrap.
    let lo_i = lo.to_isize()?;
    let span = hi.to_isize()?.checked_sub(lo_i)?.checked_add(1)? as usize;
    (span <= dense_budget(num_rows)).then_some((lo_i, span))
}

/// Single integer-key `assign_groups`.
///
/// Two paths, both assigning group ids in first-seen row order so they produce identical
/// `group_ids`, identical `reps`, and hence identical output:
///
/// - **Dense direct-map** when the key's value range is small (dictionary codes, dense
///   ids, low-cardinality enums — the common `GROUP BY <int id>` shape): index a
///   `Vec<u32>` by `key - min`. No hash, no key comparison, no indirection through
///   `reps` into the values array. Measured (single-threaded, 2 M rows, one `SUM`):
///   8.0 → 4.0 ns/row at 1 group, 11.2 → 5.9 at 1 k, 34.8 → 23.7 at 10 k.
/// - **Hash table** otherwise (sparse or huge-range keys), presized to the worst case so a
///   high-cardinality morsel never pays a rehash cascade.
fn assign_groups_int<T>(
    arr: &ArrayRef,
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError>
where
    T: ArrowPrimitiveType,
    T::Native: std::hash::Hash + Eq + PartialOrd,
{
    let (group_ids, reps) = int_group_ids::<T>(arr.as_primitive::<T>(), num_rows);
    let num_groups = reps.len();
    let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Single `Float64` key `assign_groups`, grouping on each value's canonical `u64` bits.
///
/// [`canon_f64`] folds negative zero into positive zero and every NaN into one value, giving the
/// SQL/DuckDB grouping semantics; those integers then group through [`int_group_ids`] (reusing
/// its dense-map and hash fast paths). The representative group column is `take`n from the
/// original float array so its type and exact first-seen value carry through. Caller gates on a
/// null-free column.
fn assign_groups_f64(
    arr: &ArrayRef,
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    let a = arr.as_primitive::<Float64Type>();
    let keys: Vec<u64> = a.values().iter().map(|&v| canon_f64(v)).collect();
    let key_arr = arrow::array::UInt64Array::from(keys);
    let (group_ids, reps) = int_group_ids::<UInt64Type>(&key_arr, num_rows);
    let num_groups = reps.len();
    let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Assign a dense group id to every row over an integer key, returning `(group_ids, reps)`.
///
/// `reps[g]` is the first-seen row index of group `g`, so the caller builds the output group
/// column with a single `take` — from the key array (the plain-int path) *or* from a
/// dictionary the key indexes (the dictionary path), which is the only thing the two differ
/// in. Two strategies, both first-seen order: a **dense direct-map** when the value range is
/// small (dictionary codes, low-cardinality ids — no hash, no comparison), else a hash table.
fn int_group_ids<T>(a: &arrow::array::PrimitiveArray<T>, num_rows: usize) -> (Vec<u32>, Vec<u32>)
where
    T: ArrowPrimitiveType,
    T::Native: std::hash::Hash + Eq + PartialOrd,
{
    let mut reps: Vec<u32> = Vec::new(); // group_id -> first-seen row index
    let mut group_ids = Vec::with_capacity(num_rows);

    // A nullable key keeps the hash path: nulls form one SQL group, which the direct map
    // has no slot for.
    if a.null_count() == 0 && num_rows > 0 {
        if let Some((lo, span)) = dense_span::<T>(a, num_rows) {
            let mut map: Vec<u32> = vec![u32::MAX; span];
            // Walk the values **slice** into a pre-sized output, rather than `a.value(i)` into
            // a `push`. Both halves are per-row overhead on the engine's hottest loop and
            // neither buys anything: `PrimitiveArray::value` bounds-checks an index the
            // iterator already proves, and `push` re-checks capacity and updates a length that
            // `with_capacity` already fixed. Zipping two slices of equal length elides both.
            //
            // Worth the fuss because of where this sits: on a 100-group `SUM` over 10M rows —
            // the commonest aggregate there is — group assignment profiles at **40%**, nearly
            // three times the scatter-add it feeds.
            let mut group_ids = vec![0u32; num_rows];
            for (i, (out, v)) in group_ids
                .iter_mut()
                .zip(&a.values()[..num_rows])
                .enumerate()
            {
                // Wrapping arithmetic on the bit pattern: every value lies in `[min, max]`, so
                // `v - min` is in `[0, span)` modulo 2^64, for signed and unsigned keys alike.
                let slot = &mut map[v.as_usize().wrapping_sub(lo as usize)];
                if *slot == u32::MAX {
                    *slot = reps.len() as u32;
                    reps.push(i as u32);
                }
                *out = *slot;
            }
            return (group_ids, reps);
        }
    }

    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    // The table stores `(key, group_id)`, **not** the group id alone.
    //
    // Holding only the id costs four bytes a slot instead of sixteen, which looks like the
    // cache-friendly choice and is the opposite. Verifying a probe then has to recover the
    // key it is comparing against, and the only route back is `a.value(reps[g])` — two
    // dependent loads, the second landing at a random offset in the *whole input column*.
    // That array is `8 × num_rows` (32 MiB at 4 M rows), so on a key too sparse for the dense
    // map above, every probe takes a guaranteed cache miss that the hash lookup itself
    // already paid for once. Measured single-threaded, one `SUM` over an `Int64` key:
    // **146.6 ns/row** at 1.7 M groups and **308.0 ns/row** at 5.1 M, against 5.5-11.7 ns/row
    // on the dense path — a cliff far too steep for the extra work being done.
    //
    // Inlining the key removes the indirection outright: the comparison reads a value the
    // probe has already pulled into cache. The table is 4x wider, which is the trade, and it
    // is worth it precisely when the key is sparse — the case that reaches here at all.
    //
    // `reps` is still built, because the output group column is `take`n from it, but it is
    // now write-only on this path and never read inside the probe loop.
    let mut table: HashTable<(T::Native, u32)> =
        HashTable::with_capacity(group_table_capacity(num_rows));
    let mut null_gid: Option<u32> = None;
    // **No `GroupGrowth` here, and that is measured rather than an oversight.** Presizing this
    // table from the observed density is a 0.80-0.93x *regression* across 500 to 660,000
    // groups, because the entry is `(key, group_id)` — sixteen bytes, four times the composite
    // path's — so a table sized for the final group count scatters every probe from row zero,
    // where doubling into it keeps the live set compact for most of the pass. See
    // `competitor_technique_review.md` item 26.
    //
    // **A run of equal keys is looked up once.** The row before is the one group id this loop
    // can know without a probe, and a clustered key — a fact table in its surrogate-key order,
    // `lineitem` by `l_orderkey`, the output of a stable hash shuffle of such a table — repeats
    // it for most rows: TPC-H `GROUP BY l_orderkey` averages four rows per order, so three
    // probes in four were a hash, a random load into a 15M-group table and a compare, to learn
    // the id the previous row already had. The reuse is exact (the id of an equal key *is*
    // that id, and first-seen order is unchanged because the run's first row assigned it), and
    // on an unclustered key it costs one compare against a register per row, a branch that
    // predicts "different" every time.
    let mut prev: Option<(T::Native, u32)> = None;
    for i in 0..num_rows {
        if a.is_null(i) {
            let gid = *null_gid.get_or_insert_with(|| {
                let g = reps.len() as u32;
                reps.push(i as u32);
                g
            });
            group_ids.push(gid);
            prev = None;
            continue;
        }
        let v = a.value(i);
        if let Some((pv, pg)) = prev {
            if pv == v {
                group_ids.push(pg);
                continue;
            }
        }
        let hash = state.hash_one(v);
        let gid = match table.entry(hash, |&(k, _)| k == v, |&(k, _)| state.hash_one(k)) {
            Entry::Occupied(e) => e.get().1,
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                e.insert((v, gid));
                gid
            }
        };
        group_ids.push(gid);
        prev = Some((v, gid));
    }
    (group_ids, reps)
}

/// Single dictionary-key `assign_groups`: group by the dictionary's integer **codes** rather
/// than decoding it to values and hashing those.
///
/// A dictionary column's `keys` are already a dense low-cardinality integer key, so routing
/// them through [`int_group_ids`] hits the same direct-map fast path a plain `GROUP BY <id>`
/// does — and skips the O(rows) decode the FFI boundary would otherwise pay to materialize
/// the values (~36 ms at 6 M rows). The group column is `take`n from the dictionary at each
/// group's first-seen row, then decoded once to the value type (tiny — one row per group).
///
/// Correct only when the dictionary is **canonical** (its values are distinct): otherwise two
/// codes could denote the same value and grouping by code would split one SQL group in two.
/// A non-canonical dictionary — or one with a null code or null value, whose SQL null-group
/// coalescing the code path does not model — falls back to decoding, which is exactly the
/// pre-existing behavior. Both the guard scan and the canonical-values check are over the
/// (small) value array, cheap next to the per-row decode they replace.
fn assign_groups_dict(
    arr: &ArrayRef,
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    let dict = arr.as_any_dictionary();
    let values = dict.values();
    let value_type = values.data_type().clone();
    // Decode-and-fall-back for the cases the code path cannot serve correctly.
    if dict.keys().null_count() != 0 || values.null_count() != 0 || !values_are_distinct(values)? {
        let decoded = arrow::compute::cast(arr, &value_type)?;
        return assign_groups(std::slice::from_ref(&decoded), num_rows);
    }
    // Group by the codes. `keys` is one of the signed/unsigned integer index types.
    let keys = dict.keys();
    macro_rules! by_keys {
        ($T:ty) => {{
            let (group_ids, reps) = int_group_ids::<$T>(keys.as_primitive::<$T>(), num_rows);
            (group_ids, reps)
        }};
    }
    use arrow::datatypes::DataType;
    let (group_ids, reps) = match keys.data_type() {
        DataType::Int8 => by_keys!(Int8Type),
        DataType::Int16 => by_keys!(Int16Type),
        DataType::Int32 => by_keys!(Int32Type),
        DataType::Int64 => by_keys!(Int64Type),
        DataType::UInt8 => by_keys!(UInt8Type),
        DataType::UInt16 => by_keys!(UInt16Type),
        DataType::UInt32 => by_keys!(UInt32Type),
        DataType::UInt64 => by_keys!(UInt64Type),
        _ => {
            // An exotic key type: decode and use the general path.
            let decoded = arrow::compute::cast(arr, &value_type)?;
            return assign_groups(std::slice::from_ref(&decoded), num_rows);
        }
    };
    let num_groups = reps.len();
    // The distinct group-key values, one per group (first-seen row), decoded to the plain
    // value type — small (num_groups rows), so this decode is not the O(rows) one avoided.
    let group_vals = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
    let group_columns = vec![arrow::compute::cast(&group_vals[0], &value_type)?];
    Ok((group_ids, num_groups, group_columns))
}

/// Whether every value in `values` is distinct — a canonical dictionary's invariant.
///
/// Computed by group-assigning the (small) value array itself: distinct iff the group count
/// equals the value count. `values` is the dictionary's value list, not the per-row column,
/// so this is cheap next to the per-row decode the dictionary path avoids.
pub(super) fn values_are_distinct(values: &ArrayRef) -> Result<bool, RuntimeError> {
    let (_ids, n, _cols) = assign_groups(std::slice::from_ref(values), values.len())?;
    Ok(n == values.len())
}

/// Single string/binary-key `assign_groups`: hash each value's bytes directly (no row
/// encoding), the byte-keyed analog of [`assign_groups_int`]. Nulls form one group
/// (SQL semantics); the output key column is the representative rows `take`n from the
/// input, so the type and nulls carry through.
fn assign_groups_bytes<T>(
    arr: &ArrayRef,
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError>
where
    T: arrow::array::types::ByteArrayType,
    for<'a> &'a T::Native: std::hash::Hash + Eq,
{
    let a = arr.as_bytes::<T>();
    // Short-string fast path: when every key is null-free and ≤ 7 bytes (the flag / status /
    // short-code columns that dominate low-cardinality TPC-H group-bys — `l_returnflag`,
    // `l_linestatus`, `o_orderpriority`'s prefix), pack `(len, bytes)` into one `u64` and group
    // on that integer. This routes a low-cardinality key straight to `int_group_ids`' dense
    // direct-map — no per-row `ahash` over a byte slice, no hash-table probe. Distinct
    // `(len, bytes)` pairs map to distinct `u64`s (length in the high byte, bytes little-endian
    // in the low 56 bits), so the group ids and first-seen reps are identical to the hash path
    // below — a pure performance short-circuit. The representative group column is still
    // `take`n from the original byte array, so its type and values carry through unchanged.
    if a.null_count() == 0 {
        // Single-byte keys (`l_returnflag`, `l_linestatus` — the two hottest TPC-H group keys)
        // are the extreme case: the values buffer is exactly one contiguous byte per row, so we
        // read it straight as a `&[u8]` and dense-map on the byte value (256 slots). No offset
        // indirection, no `u64` scratch array, no hashing — one pass over `num_rows` bytes.
        if let Some((ids, reps)) = byte1_group_ids::<T>(a, num_rows) {
            let num_groups = reps.len();
            let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
            return Ok((ids, num_groups, group_columns));
        }
        // Short strings (≤ 7 bytes): pack `(len, bytes)` into a `u64` and group on the integer,
        // routing a low-cardinality key to `int_group_ids`' dense direct-map instead of hashing
        // byte slices. Distinct `(len, bytes)` → distinct `u64`, so the groups are identical.
        if let Some(packed) = pack_short_bytes::<T>(a, num_rows) {
            let (group_ids, reps) = super::short_key::short_group_ids(&packed);
            let num_groups = reps.len();
            let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
            return Ok((group_ids, num_groups, group_columns));
        }
        // Medium strings (≤ 15 bytes): the same trick one register wider. The composite-key
        // path already packs several such columns into a `u128` and compares that value
        // *inline*; a single column is the same shape with one slot, and it is the shape a
        // high-cardinality key most often has — an id, a SKU, a country-and-code, a formatted
        // date. Without it the probe verifies against `rep_bytes[g]`, whose target lives at a
        // random offset in a value buffer far too large to cache: on a 12-byte key with 100 k
        // groups over 10 M rows, that miss is the whole difference.
        //
        // The `u128` layout is `packed_layout`'s single-column case exactly — a length tag
        // then the bytes, little-endian — so distinct values map to distinct keys and the
        // group ids match the hash path below.
        if let Some(packed) = pack_medium_bytes::<T>(a, num_rows) {
            let (group_ids, reps) = group_by_u128(&packed);
            let num_groups = reps.len();
            let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
            return Ok((group_ids, num_groups, group_columns));
        }
    }
    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    let mut table: HashTable<u32> = HashTable::with_capacity(group_table_capacity(num_rows));
    let mut reps: Vec<u32> = Vec::new(); // group_id -> first-seen row index
                                         // Each group's representative bytes, held beside its id. Equality then compares the
                                         // probe value against this slice directly, instead of re-fetching the rep row through
                                         // the array's offsets buffer (`a.value(reps[g])`) — a dependent load into a cold,
                                         // randomly-addressed buffer on every hash-chain step. The slices borrow the array's
                                         // values buffer (stable for the array's lifetime), so this copies nothing. ~25% faster
                                         // on the low-cardinality GROUP BYs that dominate TPC-H (l_returnflag, l_linestatus,
                                         // o_orderpriority), where the same few chains are walked millions of times.
    let mut rep_bytes: Vec<&[u8]> = Vec::new();
    let mut group_ids = Vec::with_capacity(num_rows);
    let mut null_gid: Option<u32> = None;

    for i in 0..num_rows {
        if a.is_null(i) {
            let gid = *null_gid.get_or_insert_with(|| {
                let g = reps.len() as u32;
                reps.push(i as u32);
                rep_bytes.push(&[]); // never compared (the null group skips the table)
                g
            });
            group_ids.push(gid);
            continue;
        }
        let v: &[u8] = a.value(i).as_ref();
        let hash = state.hash_one(v);
        let gid = match table.entry(
            hash,
            |&g| rep_bytes[g as usize] == v,
            |&g| state.hash_one(rep_bytes[g as usize]),
        ) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                rep_bytes.push(v);
                e.insert(gid);
                gid
            }
        };
        group_ids.push(gid);
    }

    let num_groups = reps.len();
    let group_columns = group_columns(std::slice::from_ref(arr), reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Group a null-free byte array whose every value is exactly one byte, or `None` if any value
/// is not length-1 (the caller then tries the wider short-string / hash paths).
///
/// Length-1 means the values buffer is `num_rows` contiguous bytes starting at the array's first
/// offset, so row `i`'s key is simply `bytes[i]`. A 256-slot direct map turns grouping into a
/// single branch-light pass with no hashing, no probing, and no scratch allocation — the fastest
/// possible path for the flag/status columns that dominate low-cardinality TPC-H group-bys.
/// First-seen order and representatives match the hash oracle exactly (each new byte value takes
/// the next group id at its first-seen row).
fn byte1_group_ids<T>(a: &GenericByteArray<T>, num_rows: usize) -> Option<(Vec<u32>, Vec<u32>)>
where
    T: arrow::array::types::ByteArrayType,
{
    if num_rows == 0 {
        return None;
    }
    let offsets = a.value_offsets();
    let first = offsets[0];
    // Every value length-1 ⇔ the span is exactly `num_rows` bytes. `value_offsets` is monotone,
    // so this single subtraction rules out any longer (or empty) value without scanning them.
    let last = offsets[num_rows];
    if last.as_usize().wrapping_sub(first.as_usize()) != num_rows {
        return None;
    }
    let base = first.as_usize();
    let bytes = &a.value_data()[base..base + num_rows];
    let mut slot = [u32::MAX; 256];
    let mut reps: Vec<u32> = Vec::new();
    // Written into a pre-sized buffer rather than `push`ed: a `push` re-checks capacity and
    // bumps a length on every row of the loop the engine's flag-keyed aggregates spend a third
    // of their time in, and zipping two equal-length slices proves every index for free.
    let mut group_ids = vec![0u32; num_rows];
    for (i, (out, &b)) in group_ids.iter_mut().zip(bytes).enumerate() {
        let s = &mut slot[b as usize];
        if *s == u32::MAX {
            *s = reps.len() as u32;
            reps.push(i as u32);
        }
        *out = *s;
    }
    Some((group_ids, reps))
}

/// Group a composite key whose every column is a null-free length-1 byte string, or `None` if
/// any column is not that shape. Each row's key is `byte(col0) | byte(col1)<<8 | ...` — one byte
/// per column, no length tags (all lengths are 1). Injective across distinct byte tuples, so the
/// groups match the packed/hash oracle; and the tight packing keeps the value range small, so the
/// downstream `int_group_ids` takes its dense direct-map. Caller gates on ≤ 8 columns.
fn bytes1_multi_group_ids(cols: &[ArrayRef], num_rows: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    use arrow::datatypes::DataType::{Binary, LargeUtf8, Utf8};
    // Each column's contiguous length-1 byte slice (base offset applied), or bail.
    let mut byte_cols: Vec<&[u8]> = Vec::with_capacity(cols.len());
    for a in cols {
        if a.null_count() != 0 {
            return None;
        }
        let (data, offsets_len1): (&[u8], bool) = match a.data_type() {
            Utf8 => len1_bytes(a.as_string::<i32>(), num_rows)?,
            LargeUtf8 => len1_bytes(a.as_string::<i64>(), num_rows)?,
            Binary => len1_bytes(a.as_binary::<i32>(), num_rows)?,
            _ => return None,
        };
        debug_assert!(offsets_len1);
        byte_cols.push(data);
    }
    // Two single-byte keys (the `GROUP BY l_returnflag, l_linestatus` shape — TPC-H Q1) are the
    // dominant case, so serve them with a **single pass**: the two bytes form a 16-bit index
    // `b0 | b1<<8` into a 64 k-slot direct map, exactly as the one-byte path dense-maps 256 slots.
    // This replaces the general path's three passes (build a `u64` key per row, scan it for its
    // min/max span, then map) with one. The 256 KiB map is zeroed per morsel, but that cost is
    // trivial next to the passes it removes and fully parallel across morsels. Distinct byte pairs
    // map to distinct indices, so the groups and first-seen reps are identical to the oracle.
    if let [c0, c1] = byte_cols[..] {
        let mut slot = vec![u32::MAX; 1 << 16];
        let mut reps: Vec<u32> = Vec::new();
        // Pre-sized and zipped for the reason `byte1_group_ids` gives.
        let mut group_ids = vec![0u32; num_rows];
        for (i, ((out, &b0), &b1)) in group_ids.iter_mut().zip(c0).zip(c1).enumerate() {
            let s = &mut slot[(b0 as usize) | ((b1 as usize) << 8)];
            if *s == u32::MAX {
                *s = reps.len() as u32;
                reps.push(i as u32);
            }
            *out = *s;
        }
        return Some((group_ids, reps));
    }
    // Three or more single-byte columns: pack one byte per column into a `u64` (injective, since
    // every length is 1) and route to the integer dense-map. A 3+-byte index would need a map too
    // large to zero per morsel, so the packed `int_group_ids` (which dense-spans the actual value
    // range) is the right shape here.
    let mut keys: Vec<u64> = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let mut k = 0u64;
        for (j, bytes) in byte_cols.iter().enumerate() {
            k |= u64::from(bytes[i]) << (8 * j);
        }
        keys.push(k);
    }
    let arr = arrow::array::UInt64Array::from(keys);
    Some(int_group_ids::<UInt64Type>(&arr, num_rows))
}

/// The contiguous length-1 values slice of a byte array (offset base applied), or `None` if not
/// every value is exactly one byte. `(slice, true)` on success; the bool documents the invariant.
fn len1_bytes<T>(a: &GenericByteArray<T>, num_rows: usize) -> Option<(&[u8], bool)>
where
    T: arrow::array::types::ByteArrayType,
{
    if num_rows == 0 {
        return None;
    }
    let offsets = a.value_offsets();
    let base = offsets[0].as_usize();
    if offsets[num_rows].as_usize().wrapping_sub(base) != num_rows {
        return None;
    }
    Some((&a.value_data()[base..base + num_rows], true))
}

/// `(len, bytes)` packed into a `u128` per row, or `None` when some value exceeds 15 bytes.
///
/// The single-column form of [`pack_u128_keys`], and byte-for-byte the layout that produces
/// for a one-column `packed_layout`: the length tag in byte 0, the value little-endian above
/// it. Declines on the first over-long value, so a column of long strings pays one pass over
/// the offsets rather than a full pack it would throw away.
fn pack_medium_bytes<T>(a: &GenericByteArray<T>, num_rows: usize) -> Option<Vec<u128>>
where
    T: arrow::array::types::ByteArrayType,
{
    let offsets = a.value_offsets();
    let data = a.value_data();
    if offsets
        .windows(2)
        .any(|w| (w[1] - w[0]).as_usize() > PACKED_MAX_INLINE_BYTES)
    {
        return None;
    }
    let mut out = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let (lo, hi) = (offsets[i].as_usize(), offsets[i + 1].as_usize());
        let v = &data[lo..hi];
        let mut buf = [0u8; 16];
        buf[0] = v.len() as u8;
        buf[1..=v.len()].copy_from_slice(v);
        out.push(u128::from_le_bytes(buf));
    }
    Some(out)
}

/// Value bytes that fit beside their length tag inside one `u128` key.
const PACKED_MAX_INLINE_BYTES: usize = 15;

/// Multi-column all-`Int64` `assign_groups`: hash/compare the raw `i64` values of every
/// key column directly, skipping the `RowConverter` encode the general path runs per row.
/// `cols` are the (null-free) `Int64` key columns; `group_keys` the originals the
/// representative group columns are `take`n from (so type carries through). Callers gate
/// this on all-`Int64`, null-free keys — a nullable/other-typed key uses the row-encoded
/// oracle, which this reproduces exactly (same first-seen group ids and reps).
/// Per-column minima and mixed-radix strides when the *product* of the columns' value
/// ranges fits the dense-map budget, else `None`. All arithmetic goes through `i128` /
/// `checked_mul`, so an overflowing range falls back to the hash path rather than wrapping.
fn dense_multi_span(
    cols: &[&Int64Array],
    num_rows: usize,
) -> Option<(Vec<i64>, Vec<usize>, usize)> {
    let budget = num_rows
        .saturating_mul(DENSE_SPAN_ROW_FACTOR)
        .clamp(1024, DENSE_SPAN_MAX);
    let mut lows = Vec::with_capacity(cols.len());
    let mut spans: Vec<usize> = Vec::with_capacity(cols.len());
    // The running product is checked against the budget **inside** the loop, so a key that
    // cannot be dense stops scanning at the column that proves it. This pass reads every row
    // of every key column and is the one part of the decision that is never free, so on the
    // shapes that decline — a high-cardinality composite key, which is exactly where the hash
    // path below is already the expensive one — it is the difference between paying for one
    // column and paying for all of them. The columns scanned before the exit are the same
    // ones, in the same order, so an eligible key still yields identical `lows` and `spans`.
    let mut total: usize = 1;
    for c in cols {
        // Folded over the value slice rather than through `value(i)`, so the min/max pass
        // vectorizes.
        let values: &[i64] = c.values().as_ref();
        let (lo, hi) = values[..num_rows]
            .iter()
            .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let span = usize::try_from(i128::from(hi) - i128::from(lo) + 1).ok()?;
        total = total.checked_mul(span)?;
        if total > budget {
            return None;
        }
        lows.push(lo);
        spans.push(span);
    }
    // Row-major strides: the last column varies fastest.
    let mut strides = vec![1usize; cols.len()];
    for j in (0..cols.len().saturating_sub(1)).rev() {
        strides[j] = strides[j + 1] * spans[j + 1];
    }
    Some((lows, strides, total))
}

/// Dense direct-map group ids for a composite integer key, over the mixed-radix index
/// [`dense_multi_span`] derived.
///
/// Two things keep this loop tight, and the version it replaces had neither. The index
/// arithmetic runs in `usize`, not `i128`: every column's span was proved to fit the budget,
/// so `value - low` lies in `0 .. span` and a wrapping subtract is exact — where the `i128`
/// form emitted a 128-bit multiply per column per row. And the **two-column case is its own
/// loop**, because that is what nearly every composite key is: with the column count known
/// the bounds checks fold away and the two value slices stream contiguously, against a
/// `Vec`-indexed inner loop the compiler could neither unroll nor hoist.
///
/// Group ids are handed out in first-seen row order, identical to the hash path below.
fn dense_multi_ids(
    cols: &[&Int64Array],
    lows: &[i64],
    strides: &[usize],
    span: usize,
    num_rows: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut map: Vec<u32> = vec![u32::MAX; span];
    let mut reps: Vec<u32> = Vec::new();
    // Written through a pre-sized slice rather than pushed. `push` re-checks the capacity and
    // re-reads the length on every row, and this loop's whole body is a handful of
    // instructions — so that bookkeeping is a measurable share of it rather than noise.
    let mut group_ids: Vec<u32> = vec![0; num_rows];
    macro_rules! assign {
        ($out:expr, $idx:expr, $row:expr) => {{
            let slot = &mut map[$idx];
            if *slot == u32::MAX {
                *slot = reps.len() as u32;
                reps.push($row as u32);
            }
            *$out = *slot;
        }};
    }
    if let [a, b] = cols {
        // Zipped, not indexed: iterating the two value slices together with the output
        // elides the per-row bounds check on all three, which the index form re-emits
        // because nothing proves `i` is in range for each of them independently.
        let (la, lb) = (lows[0], lows[1]);
        let (sa, sb) = (strides[0], strides[1]);
        let rows = &a.values()[..num_rows];
        let other = &b.values()[..num_rows];
        for (row, ((x, y), out)) in rows
            .iter()
            .zip(other.iter())
            .zip(group_ids.iter_mut())
            .enumerate()
        {
            let idx = x.wrapping_sub(la) as usize * sa + y.wrapping_sub(lb) as usize * sb;
            assign!(out, idx, row);
        }
    } else {
        let values: Vec<&[i64]> = cols.iter().map(|c| c.values().as_ref()).collect();
        for (row, out) in group_ids.iter_mut().enumerate() {
            let mut idx = 0usize;
            for ((v, &low), &stride) in values.iter().zip(lows).zip(strides) {
                idx += v[row].wrapping_sub(low) as usize * stride;
            }
            assign!(out, idx, row);
        }
    }
    (group_ids, reps)
}

/// Multiplier for [`combine_hash`]'s mixing step — DuckDB's `CombineHashScalar` constant.
const COMBINE_MUL: u64 = 0xd6e8_feb8_6659_fd93;

/// Starting value each row's composite hash folds its columns into.
const COMBINE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Avalanche one key value into a well-distributed 64-bit hash.
///
/// SplitMix64's finalizer: five shift/multiply/xor steps, no state and no table, and it
/// avalanches every input bit across the whole word. That matters more here than raw speed,
/// because `hashbrown` reads the **top seven bits** as its SIMD control tag and the low bits
/// as the bucket index, so a mixer that leaves either end correlated with the key turns a
/// probe into a linear scan.
#[inline(always)]
fn mix_key(v: i64) -> u64 {
    let mut x = v as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Fold one more column's hash into a row's running composite hash.
///
/// Order-dependent by construction — `a` is re-mixed before `b` is xored in — so
/// `(1, 2)` and `(2, 1)` are different keys, and two columns holding equal values do not
/// cancel to zero the way a bare xor would.
#[inline(always)]
fn combine_hash(a: u64, b: u64) -> u64 {
    (a ^ (a >> 32)).wrapping_mul(COMBINE_MUL) ^ b
}

/// Per-row hashes of a null-free composite `Int64` key, one **column at a time**.
///
/// The row-major alternative constructs an `ahash` hasher, walks the column list writing each
/// value into it, and finishes it — per row. This does the same work column-major instead, one tight pass per column over a contiguous `&[i64]`. It is the
/// shape DuckDB (`TightLoopCombineHash`) and Polars (`vec_hash_combine`) both use, and each
/// pass streams two slices with no hasher state to spill, no bounds check, and no indirect
/// call through a column list — the column count is loop-invariant rather than re-walked per
/// row.
///
/// The hashes stay live for the whole assignment, which is the larger half of the win: the
/// table's rehash closure fires on every growth step, and without them it has to re-read the
/// representative row out of *every* key column, one random access each into `8 x num_rows`
/// bytes. With them it is a single array read.
///
/// The `8 x num_rows` this costs is deliberate and is less than the neighbouring paths already
/// spend — `assign_groups_packed` materializes a `u128` per row, and the `RowConverter` path a
/// whole encoded row. Storing the hash in the table entry instead **measures worse**: it removes the array but quadruples the entry (4 bytes to 16), and past a few
/// hundred thousand groups the wider table costs more cache than the free rehash saves. See
/// `competitor_technique_review.md` item 26.
fn hash_columns_i64(values: &[&[i64]], num_rows: usize) -> Vec<u64> {
    let mut hashes = vec![COMBINE_SEED; num_rows];
    for v in values {
        for (h, &x) in hashes.iter_mut().zip(&v[..num_rows]) {
            *h = combine_hash(*h, mix_key(x));
        }
    }
    hashes
}

fn assign_groups_int64_multi(
    cols: &[&Int64Array],
    group_keys: &[ArrayRef],
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    // Dense composite fast path: when every column's value range is small enough that the
    // *product* of the ranges fits the span budget, the composite key is a mixed-radix
    // index into a direct map — no hashing, no per-row equality walk over the columns.
    // `GROUP BY <flag>, <status>` and `GROUP BY <bucket>, <id>` are exactly this shape.
    // Same first-seen id order as the hash path below, so the output is identical.
    if num_rows > 0 {
        if let Some((lows, strides, span)) = dense_multi_span(cols, num_rows) {
            let (group_ids, reps) = dense_multi_ids(cols, &lows, &strides, span, num_rows);
            let num_groups = reps.len();
            let group_columns = group_columns(group_keys, reps, num_rows)?;
            return Ok((group_ids, num_groups, group_columns));
        }
    }

    // **A two-column key is not delegated to `assign_groups_packed`.** The loop below verifies a
    // probe with `eq_rows(reps[g], i)`, reading the rep row in *every* key
    // column — one random access per column into an array of `8 × num_rows` bytes, on the
    // critical path of each probe. That is the defect [`int_group_ids`] carried, multiplied by
    // the column count, and it costs **362.7 ns/row** at 1.7 M groups and **469.6 ns/row** at
    // 5.1 M (single-threaded, 2 x `Int64`, one `SUM`).
    //
    // Packing the pair into the 16-byte key `assign_groups_packed` compares beside the group id
    // does fix that end: 260.6 and 299.5 ns/row, **1.4-1.6x**. It also costs a `u128` pack on
    // *every* row, which is pure overhead once the table is small enough to stay in L1 — the
    // low-cardinality composite key (`GROUP BY <region>, <status>`) measured **21.4 ns/row
    // against 12.3**, a 1.7x regression on the commoner shape. Two cached loads beat building
    // a key. Delegating needs a cardinality signal to gate it on, which is not available here
    // before the probe loop has run. The probe loop has changed since these figures were
    // taken, so re-measure before reviving the idea.

    // Raw value slices for the equality check. `Int64Array::value(i)` re-reads the array's
    // offset and re-checks its bounds on every access, and a probe makes `cols.len()` of them
    // against the representative row and as many again against the probe row.
    let values: Vec<&[i64]> = cols.iter().map(|c| &c.values()[..num_rows]).collect();
    let eq_rows = |a: usize, b: usize| -> bool { values.iter().all(|v| v[a] == v[b]) };

    // The per-row hashes stay live beside the table (see `hash_columns_i64`), so the table's
    // rehash closure — which fires on every growth step — is one array read rather than a
    // re-read of the representative row out of *every* key column, one random access each into
    // `8 x num_rows` bytes.
    let hashes = hash_columns_i64(&values, num_rows);
    let mut table: HashTable<u32> = HashTable::with_capacity(group_table_capacity(num_rows));
    let mut reps: Vec<u32> = Vec::new(); // group_id -> first-seen row index
    let mut group_ids = Vec::with_capacity(num_rows);
    // A near-unique composite key is the shape this path is least able to size for, and the
    // one the doubling cascade costs most. `GroupGrowth` extrapolates the final group count
    // from the density seen so far and reserves once. It is a pure allocation hint — see its
    // own docs.
    let mut probe = GroupGrowth::new(num_rows);
    for i in 0..num_rows {
        let hash = hashes[i];
        let gid = match table.entry(
            hash,
            |&g| eq_rows(reps[g as usize] as usize, i),
            |&g| hashes[reps[g as usize] as usize],
        ) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                e.insert(gid);
                gid
            }
        };
        group_ids.push(gid);
        if let Some(extra) = probe.extra_capacity(i, reps.len()) {
            reps.reserve(extra);
            table.reserve(extra, |&g| hashes[reps[g as usize] as usize]);
        }
    }

    let num_groups = reps.len();
    let group_columns = group_columns(group_keys, reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// A key column the mixed raw multi-key grouper can hash/compare directly: a null-free
/// `Int64`, `Float64`, `Utf8`/`LargeUtf8`, or `Binary`/`LargeBinary` column.
/// Distinct values a byte column may hold before ranking it stops paying.
///
/// Two things bound it, and they are the same two that bound `byte_sort`'s rank path. The
/// per-column map has to stay cache-resident for a lookup to beat comparing the bytes; and
/// the *wasted* work when the guess is wrong is one hash per row until the cap trips, which
/// is why the cap is a count of distinct values rather than a fraction of the rows. 65,536
/// covers the composite keys this exists for — a status, a region, a category, an id-like
/// code — and abandons a genuinely high-cardinality column after a few tens of thousands of
/// rows.
const RANK_MAX_DISTINCT: usize = 1 << 16;

/// The key columns with every byte column replaced by dense `Int64` codes, or `None` when
/// that would not pay.
///
/// `None` unless at least one column is actually a byte column (otherwise this is the
/// identity and the caller should go straight to the integer grouper) and every column is
/// either `Int64` or a null-free byte column inside [`RANK_MAX_DISTINCT`]. `Float64` is
/// excluded deliberately: it is admitted to the raw multi-key path but its grouping identity
/// is the canonicalized bit pattern (`crate::keys::canon_f64`), not the value, so ranking it
/// here would be a second, divergent definition of float equality.
///
/// Codes are assigned in first-seen order, which makes the map injective — two rows get the
/// same code exactly when they hold the same bytes — so the group ids and first-seen
/// representatives the caller derives are identical to the packed/hash oracle's.
fn ranked_byte_columns(cols: &[ArrayRef], num_rows: usize) -> Option<Vec<ArrayRef>> {
    use arrow::datatypes::DataType::{Binary, Int64, LargeBinary, LargeUtf8, Utf8};

    if !cols.iter().any(|a| {
        matches!(a.data_type(), Utf8 | LargeUtf8 | Binary | LargeBinary) && a.null_count() == 0
    }) {
        return None;
    }
    let mut out: Vec<ArrayRef> = Vec::with_capacity(cols.len());
    for a in cols {
        match a.data_type() {
            Int64 => out.push(Arc::clone(a)),
            Utf8 => out.push(rank_bytes::<Utf8Type>(a, num_rows)?),
            LargeUtf8 => out.push(rank_bytes::<LargeUtf8Type>(a, num_rows)?),
            Binary => out.push(rank_bytes::<BinaryType>(a, num_rows)?),
            LargeBinary => out.push(rank_bytes::<LargeBinaryType>(a, num_rows)?),
            _ => return None,
        }
    }
    Some(out)
}

/// One byte column's values as dense `Int64` codes in first-seen order, or `None` past
/// [`RANK_MAX_DISTINCT`].
///
/// The map borrows the array's own value buffer, so no string is copied.
fn rank_bytes<T>(arr: &ArrayRef, num_rows: usize) -> Option<ArrayRef>
where
    T: arrow::array::types::ByteArrayType,
{
    let a = arr.as_bytes::<T>();
    if a.null_count() != 0 {
        return None;
    }
    // Short values rank as packed registers: no slice hash, no `memcmp` per row.
    if let Some(packed) = pack_short_bytes::<T>(a, num_rows) {
        let codes = super::short_key::rank_short(&packed, RANK_MAX_DISTINCT)?;
        return Some(Arc::new(Int64Array::from(codes)) as ArrayRef);
    }
    let mut ids: ahash::AHashMap<&[u8], i64> = ahash::AHashMap::new();
    let mut codes: Vec<i64> = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let value: &[u8] = a.value(i).as_ref();
        let code = if let Some(&code) = ids.get(value) {
            code
        } else {
            if ids.len() == RANK_MAX_DISTINCT {
                return None; // too many distinct values for ranking to pay
            }
            let code = ids.len() as i64;
            ids.insert(value, code);
            code
        };
        codes.push(code);
    }
    Some(Arc::new(Int64Array::from(codes)) as ArrayRef)
}

/// A composite key with NULLs, as null-free `Int64` columns that group exactly as it does,
/// or `None` when some column is neither `Int64` nor a byte type, when no column holds a NULL
/// (the null-free paths already cover that), or when a nullable byte column passes
/// [`RANK_MAX_DISTINCT`].
///
/// SQL groups every NULL of a column together and apart from every value, so a NULL needs a
/// code of its own. A nullable byte column is ranked with NULL as code 0 and its values from
/// 1 in first-seen order; a nullable `Int64` column becomes two columns, a null flag and the
/// value with NULLs zeroed, because no `i64` is free to stand for NULL. Both maps are
/// injective, so two rows share a code tuple exactly when they share a key under SQL's
/// grouping, and the ids and first-seen representatives match the row-encoded oracle's.
fn nullable_codes(cols: &[ArrayRef], num_rows: usize) -> Option<Vec<ArrayRef>> {
    use arrow::datatypes::DataType::{Binary, Int64, LargeBinary, LargeUtf8, Utf8};

    if cols.iter().all(|a| a.null_count() == 0) {
        return None;
    }
    let mut out: Vec<ArrayRef> = Vec::with_capacity(cols.len() + 1);
    for a in cols {
        match a.data_type() {
            Int64 if a.null_count() == 0 => out.push(Arc::clone(a)),
            Int64 => {
                let v = a.as_primitive::<Int64Type>();
                let flags: Int64Array = (0..num_rows)
                    .map(|i| Some(i64::from(v.is_null(i))))
                    .collect();
                let values: Int64Array = (0..num_rows)
                    .map(|i| Some(if v.is_null(i) { 0 } else { v.value(i) }))
                    .collect();
                out.push(Arc::new(flags) as ArrayRef);
                out.push(Arc::new(values) as ArrayRef);
            }
            Utf8 => out.push(rank_nullable_bytes::<Utf8Type>(a, num_rows)?),
            LargeUtf8 => out.push(rank_nullable_bytes::<LargeUtf8Type>(a, num_rows)?),
            Binary => out.push(rank_nullable_bytes::<BinaryType>(a, num_rows)?),
            LargeBinary => out.push(rank_nullable_bytes::<LargeBinaryType>(a, num_rows)?),
            _ => return None,
        }
    }
    Some(out)
}

/// One byte column's values as dense `Int64` codes, NULL as 0 and values from 1 in
/// first-seen order, or `None` past [`RANK_MAX_DISTINCT`].
fn rank_nullable_bytes<T>(arr: &ArrayRef, num_rows: usize) -> Option<ArrayRef>
where
    T: arrow::array::types::ByteArrayType,
{
    let a = arr.as_bytes::<T>();
    let mut ids: ahash::AHashMap<&[u8], i64> = ahash::AHashMap::new();
    let mut codes: Vec<i64> = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        if a.is_null(i) {
            codes.push(0);
            continue;
        }
        let value: &[u8] = a.value(i).as_ref();
        let code = if let Some(&code) = ids.get(value) {
            code
        } else {
            if ids.len() == RANK_MAX_DISTINCT {
                return None;
            }
            let code = ids.len() as i64 + 1;
            ids.insert(value, code);
            code
        };
        codes.push(code);
    }
    Some(Arc::new(Int64Array::from(codes)) as ArrayRef)
}

fn is_raw_multikey_col(a: &ArrayRef) -> bool {
    use arrow::datatypes::DataType::{Binary, Float64, Int64, LargeBinary, LargeUtf8, Utf8};
    a.null_count() == 0
        && matches!(
            a.data_type(),
            Int64 | Float64 | Utf8 | LargeUtf8 | Binary | LargeBinary
        )
}

/// One key column of the mixed raw multi-key grouper, borrowed as its concrete array so
/// the hot loop hashes/compares raw values (no `RowConverter`, no per-row allocation).
enum RawKeyCol<'a> {
    Int(&'a Int64Array),
    Float(&'a arrow::array::Float64Array),
    Str32(&'a GenericStringArray<i32>),
    Str64(&'a GenericStringArray<i64>),
    Bin32(&'a GenericBinaryArray<i32>),
    Bin64(&'a GenericBinaryArray<i64>),
}

impl RawKeyCol<'_> {
    fn hash_into<H: std::hash::Hasher>(&self, i: usize, h: &mut H) {
        use std::hash::Hash;
        match self {
            RawKeyCol::Int(a) => a.value(i).hash(h),
            RawKeyCol::Float(a) => canon_f64(a.value(i)).hash(h),
            RawKeyCol::Str32(a) => a.value(i).as_bytes().hash(h),
            RawKeyCol::Str64(a) => a.value(i).as_bytes().hash(h),
            RawKeyCol::Bin32(a) => a.value(i).hash(h),
            RawKeyCol::Bin64(a) => a.value(i).hash(h),
        }
    }
    fn eq_at(&self, x: usize, y: usize) -> bool {
        match self {
            RawKeyCol::Int(a) => a.value(x) == a.value(y),
            RawKeyCol::Float(a) => canon_f64(a.value(x)) == canon_f64(a.value(y)),
            RawKeyCol::Str32(a) => a.value(x) == a.value(y),
            RawKeyCol::Str64(a) => a.value(x) == a.value(y),
            RawKeyCol::Bin32(a) => a.value(x) == a.value(y),
            RawKeyCol::Bin64(a) => a.value(x) == a.value(y),
        }
    }
}

/// Multi-column `assign_groups` for a mix of `Int64` / string / binary keys, hashing and
/// comparing the raw values directly (the caller gates on [`is_raw_multikey_col`]). Folds
/// every column's value into one hasher per row and compares element-wise on collision —
/// same first-seen group ids and representative columns as the `RowConverter` oracle, but
/// without its per-row encode + allocation (the scaling cost on a large multi-string key).
fn assign_groups_multi_raw(
    group_keys: &[ArrayRef],
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    use std::hash::{BuildHasher, Hasher};
    let cols: Vec<RawKeyCol> = group_keys
        .iter()
        .map(|a| {
            use arrow::datatypes::DataType::{
                Binary, Float64, Int64, LargeBinary, LargeUtf8, Utf8,
            };
            match a.data_type() {
                Int64 => RawKeyCol::Int(a.as_primitive::<Int64Type>()),
                Float64 => RawKeyCol::Float(a.as_primitive::<Float64Type>()),
                Utf8 => RawKeyCol::Str32(a.as_string::<i32>()),
                LargeUtf8 => RawKeyCol::Str64(a.as_string::<i64>()),
                Binary => RawKeyCol::Bin32(a.as_binary::<i32>()),
                LargeBinary => RawKeyCol::Bin64(a.as_binary::<i64>()),
                _ => unreachable!("caller gates on is_raw_multikey_col"),
            }
        })
        .collect();
    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    let hash_row = |i: usize| -> u64 {
        let mut h = state.build_hasher();
        for c in &cols {
            c.hash_into(i, &mut h);
        }
        h.finish()
    };
    let eq_rows = |a: usize, b: usize| -> bool { cols.iter().all(|c| c.eq_at(a, b)) };

    let mut table: HashTable<u32> = HashTable::with_capacity(group_table_capacity(num_rows));
    let mut reps: Vec<u32> = Vec::new(); // group_id -> first-seen row index
    let mut group_ids = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let hash = hash_row(i);
        let gid = match table.entry(
            hash,
            |&g| eq_rows(reps[g as usize] as usize, i),
            |&g| hash_row(reps[g as usize] as usize),
        ) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                e.insert(gid);
                gid
            }
        };
        group_ids.push(gid);
    }

    let num_groups = reps.len();
    let group_columns = group_columns(group_keys, reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Total packed width of the whole composite key, or `None` if it does not fit in 16 bytes
/// (so the general raw path handles it). `Int64` occupies 8 bytes; a string/binary column
/// occupies `1 + max_value_len` (a length tag plus its longest value). The per-column max
/// length is one cheap pass over the offsets — far less than the grouping it accelerates.
/// The widest composite key the packed paths will build, in bytes.
///
/// Past this the pack itself starts to cost what it saves — each row writes `PACKED_MAX_BYTES`
/// bytes whether or not the values fill them, and the group table holds one such row per
/// group — so a very wide key is better served by `assign_groups_multi_raw`, which touches
/// only the bytes that exist. 64 covers the shapes that actually appear: H2O's six-column
/// `GROUP BY id1..id6` (three 5-char strings + three `Int64` = 42 bytes) and the TPC-DS
/// multi-key aggregates, while the two-column TPC-H keys stay well inside the `u128` path.
const PACKED_MAX_BYTES: usize = 64;

fn packed_layout(cols: &[ArrayRef]) -> Option<Vec<usize>> {
    use arrow::datatypes::DataType::{Binary, Int64, LargeBinary, LargeUtf8, Utf8};
    let mut widths = Vec::with_capacity(cols.len());
    let mut total = 0usize;
    for a in cols {
        let w = match a.data_type() {
            Int64 => 8,
            Utf8 => {
                1 + bytes_max_len(
                    a.as_string::<i32>().value_data(),
                    a.as_string::<i32>().value_offsets(),
                )
            }
            LargeUtf8 => {
                1 + bytes_max_len(
                    a.as_string::<i64>().value_data(),
                    a.as_string::<i64>().value_offsets(),
                )
            }
            Binary => {
                1 + bytes_max_len(
                    a.as_binary::<i32>().value_data(),
                    a.as_binary::<i32>().value_offsets(),
                )
            }
            LargeBinary => {
                1 + bytes_max_len(
                    a.as_binary::<i64>().value_data(),
                    a.as_binary::<i64>().value_offsets(),
                )
            }
            _ => return None,
        };
        total += w;
        if total > PACKED_MAX_BYTES {
            return None;
        }
        widths.push(w);
    }
    Some(widths)
}

/// The longest single value in an offset-encoded byte array (max adjacent offset gap).
fn bytes_max_len<O: arrow::array::OffsetSizeTrait>(_data: &[u8], offsets: &[O]) -> usize {
    offsets
        .windows(2)
        .map(|w| (w[1] - w[0]).as_usize())
        .max()
        .unwrap_or(0)
}

/// Multi-column `assign_groups` for a composite key that packs into 16 bytes. Each row is
/// packed into a `u128` with the fixed per-column `widths` from [`packed_layout`]; grouping
/// then runs on that one value. Result-identical to [`assign_groups_multi_raw`].
fn assign_groups_packed(
    group_keys: &[ArrayRef],
    widths: &[usize],
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    let packed = pack_u128_keys(group_keys, widths, num_rows);
    let (group_ids, reps) = group_by_u128(&packed);
    let num_groups = reps.len();
    let group_columns = group_columns(group_keys, reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

/// Pack every row's composite key into a `u128`, **one column at a time**.
///
/// Row-at-a-time was the obvious shape and is the slow one: the per-column `match` on the
/// key's type sits inside the row loop, so a two-string key pays a branch per column per row
/// against a `Vec` the compiler cannot know the length of, and nothing about the loop
/// vectorizes. Filling column by column hoists that dispatch out — each column runs its own
/// monomorphic pass over a contiguous slice, writing into a slot no other column touches.
///
/// The byte layout is unchanged: column `j` still owns bytes `offs[j] .. offs[j] + widths[j]`
/// of the little-endian `u128`, a string still writes a length tag then its bytes, and the
/// slots start zeroed — so `|=` writes exactly what the row-wise `copy_from_slice` wrote and
/// the group ids are identical.
fn pack_u128_keys(group_keys: &[ArrayRef], widths: &[usize], num_rows: usize) -> Vec<u128> {
    use arrow::datatypes::DataType::{Binary, Int64, LargeBinary, LargeUtf8, Utf8};

    let mut packed = vec![0u128; num_rows];
    let mut off = 0usize;
    for (a, &w) in group_keys.iter().zip(widths) {
        let shift = (off * 8) as u32;
        match a.data_type() {
            Int64 => {
                let values = a.as_primitive::<Int64Type>().values();
                for (slot, &v) in packed.iter_mut().zip(values.iter()) {
                    *slot |= u128::from(v as u64) << shift;
                }
            }
            Utf8 => pack_bytes_column(&mut packed, a.as_string::<i32>(), shift),
            LargeUtf8 => pack_bytes_column(&mut packed, a.as_string::<i64>(), shift),
            Binary => pack_bytes_column(&mut packed, a.as_binary::<i32>(), shift),
            LargeBinary => pack_bytes_column(&mut packed, a.as_binary::<i64>(), shift),
            _ => unreachable!("packed_layout gates the types"),
        }
        off += w;
    }
    packed
}

/// OR one byte column's `(length, bytes)` into each row's slot at `shift`.
///
/// Reads the offsets and the value buffer directly rather than through `value(i)`, which
/// re-derives both per call. `packed_layout` sized the slot from this column's own longest
/// value, so the shifted contribution always fits inside it.
fn pack_bytes_column<T>(packed: &mut [u128], a: &GenericByteArray<T>, shift: u32)
where
    T: arrow::array::types::ByteArrayType,
{
    let offsets = a.value_offsets();
    let data = a.value_data();
    for (i, slot) in packed.iter_mut().enumerate() {
        let (lo, hi) = (offsets[i].as_usize(), offsets[i + 1].as_usize());
        let v = &data[lo..hi];
        *slot |= (v.len() as u128) << shift;
        if !v.is_empty() {
            let mut buf = [0u8; 16];
            buf[..v.len()].copy_from_slice(v);
            *slot |= u128::from_le_bytes(buf) << (shift + 8);
        }
    }
}

/// Dense group ids for rows already reduced to one `u128` key each, with the key held
/// **beside** the id.
///
/// The table stores `(key, group_id)` so verifying a probe compares a value the lookup has
/// already pulled into cache — the same argument [`int_group_ids`] makes for its inlined key,
/// and the reason a 12-byte string key stops chasing the source array's offsets on every
/// hash-chain step. `reps` is still built for the output group columns, but nothing in the
/// loop reads it.
///
/// Shared by every producer of a packed key so they cannot drift on group order: ids are
/// handed out in first-seen row order, which is what `group_columns` assumes.
fn group_by_u128(packed: &[u128]) -> (Vec<u32>, Vec<u32>) {
    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    let mut table: HashTable<(u128, u32)> =
        HashTable::with_capacity(group_table_capacity(packed.len()));
    let mut reps: Vec<u32> = Vec::new();
    let mut group_ids = Vec::with_capacity(packed.len());
    for (i, &pk) in packed.iter().enumerate() {
        let hash = state.hash_one(pk);
        let gid = match table.entry(hash, |&(k, _)| k == pk, |&(k, _)| state.hash_one(k)) {
            Entry::Occupied(e) => e.get().1,
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                e.insert((pk, gid));
                gid
            }
        };
        group_ids.push(gid);
    }
    (group_ids, reps)
}

/// Write a string/binary value into its slot: a length tag then the bytes. The `packed_layout`
/// gate guarantees `1 + v.len()` fits the slot, so the length never exceeds 255.
fn write_bytes_at(buf: &mut [u8], off: usize, v: &[u8]) {
    buf[off] = v.len() as u8;
    buf[off + 1..off + 1 + v.len()].copy_from_slice(v);
}

/// Multi-column `assign_groups` for a composite key wider than a `u128` but no wider than
/// [`PACKED_MAX_BYTES`].
///
/// The `u128` path's argument for why packing is *identical* to comparing the columns
/// one at a time carries over unchanged: fixed per-column slots stop one column bleeding
/// into the next, and a length tag stops a short string aliasing a padded longer one, so
/// distinct composite keys pack to distinct rows and equal ones to equal rows. Only the
/// key's storage differs — a `stride`-byte slice instead of a register — so this is a pure
/// short-circuit for [`assign_groups_multi_raw`] and returns the same group ids and the
/// same first-seen representatives.
///
/// What it buys is the same thing the `u128` path buys, at a width that path cannot reach:
/// one hash over one contiguous row and one `memcmp` on probe, in place of a per-row hasher
/// plus a per-column `hash_into` and `eq_at` that re-read the representative row's values
/// through their offset buffers. H2O `groupby` q10 (`GROUP BY id1..id6`, a 42-byte key) is
/// the shape this exists for; it is also the one the benchmark's own notes expect Batcher to
/// win and where it was losing worst.
///
/// Memory is bounded by the *answer*, not the input: the packed key is built in a stack
/// buffer per row and only each group's key is retained, so the table costs
/// `num_groups * stride` — the same shape as the `u128` path's `Vec<u128>`.
fn assign_groups_packed_wide(
    group_keys: &[ArrayRef],
    widths: &[usize],
    stride: usize,
    num_rows: usize,
) -> Result<(Vec<u32>, usize, Vec<ArrayRef>), RuntimeError> {
    let cols: Vec<RawKeyCol> = group_keys
        .iter()
        .map(|a| {
            use arrow::datatypes::DataType::{Binary, Int64, LargeBinary, LargeUtf8, Utf8};
            match a.data_type() {
                Int64 => RawKeyCol::Int(a.as_primitive::<Int64Type>()),
                Utf8 => RawKeyCol::Str32(a.as_string::<i32>()),
                LargeUtf8 => RawKeyCol::Str64(a.as_string::<i64>()),
                Binary => RawKeyCol::Bin32(a.as_binary::<i32>()),
                LargeBinary => RawKeyCol::Bin64(a.as_binary::<i64>()),
                _ => unreachable!("packed_layout gates the types"),
            }
        })
        .collect();
    let mut offs = Vec::with_capacity(widths.len());
    let mut acc = 0usize;
    for &w in widths {
        offs.push(acc);
        acc += w;
    }

    // One row packs into a stack buffer; only the *groups*' keys are retained, exactly as the
    // `u128` path retains `keys: Vec<u128>`. Packing every row up front would read better but
    // costs `num_rows * stride` bytes, and `assign_groups` is called on a whole shuffle
    // partition (~645,000 rows measured), not only on a 16,384-row morsel — an O(rows) buffer
    // the path this generalizes never had. Keyed by group, the table is bounded by the answer's
    // own size.
    let pack_into = |buf: &mut [u8; PACKED_MAX_BYTES], i: usize| {
        buf[..stride].fill(0);
        for (c, &o) in cols.iter().zip(&offs) {
            match c {
                RawKeyCol::Int(a) => buf[o..o + 8].copy_from_slice(&a.value(i).to_le_bytes()),
                RawKeyCol::Float(_) => unreachable!("packed_layout excludes Float64"),
                RawKeyCol::Str32(a) => write_bytes_at(buf, o, a.value(i).as_bytes()),
                RawKeyCol::Str64(a) => write_bytes_at(buf, o, a.value(i).as_bytes()),
                RawKeyCol::Bin32(a) => write_bytes_at(buf, o, a.value(i)),
                RawKeyCol::Bin64(a) => write_bytes_at(buf, o, a.value(i)),
            }
        }
    };

    let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
    let mut table: HashTable<u32> = HashTable::with_capacity(group_table_capacity(num_rows));
    let mut reps: Vec<u32> = Vec::new();
    let mut keys: Vec<u8> = Vec::new(); // group_id -> its packed key, `stride` bytes each
    let mut group_ids = Vec::with_capacity(num_rows);
    let mut probe = GroupGrowth::new(num_rows);
    let mut buf = [0u8; PACKED_MAX_BYTES];
    for i in 0..num_rows {
        pack_into(&mut buf, i);
        let key = &buf[..stride];
        let hash = state.hash_one(key);
        let gid = match table.entry(
            hash,
            |&g| &keys[g as usize * stride..(g as usize + 1) * stride] == key,
            |&g| state.hash_one(&keys[g as usize * stride..(g as usize + 1) * stride]),
        ) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let gid = reps.len() as u32;
                reps.push(i as u32);
                keys.extend_from_slice(key);
                e.insert(gid);
                gid
            }
        };
        group_ids.push(gid);
        if let Some(extra) = probe.extra_capacity(i, reps.len()) {
            table.reserve(extra, |&g| {
                state.hash_one(&keys[g as usize * stride..(g as usize + 1) * stride])
            });
            // `keys` is the widest per-group structure here (`stride` bytes against the
            // table's four), so the doubling cascade `GroupGrowth` exists to remove costs
            // more in it than in the table: at H2O q10's 49-byte key it re-copies ~1 MB per
            // partition. The same projection sizes both.
            reps.reserve(extra);
            keys.reserve(extra * stride);
        }
    }
    let num_groups = reps.len();
    let group_columns = group_columns(group_keys, reps, num_rows)?;
    Ok((group_ids, num_groups, group_columns))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int32Array, Int64Array, StringArray, UInt64Array};

    use super::*;

    /// Naive first-seen grouping — the semantics both `assign_groups_int` paths must match.
    fn reference(vals: &[Option<i64>]) -> (Vec<u32>, usize, Vec<u32>) {
        let mut seen: Vec<Option<i64>> = Vec::new();
        let mut reps: Vec<u32> = Vec::new();
        let mut ids = Vec::with_capacity(vals.len());
        for (i, v) in vals.iter().enumerate() {
            if let Some(g) = seen.iter().position(|s| s == v) {
                ids.push(g as u32)
            } else {
                ids.push(seen.len() as u32);
                seen.push(*v);
                reps.push(i as u32);
            }
        }
        (ids, seen.len(), reps)
    }

    fn check_i64(vals: Vec<Option<i64>>) {
        let arr: ArrayRef = Arc::new(Int64Array::from(vals.clone()));
        let (ids, n, cols) = assign_groups(std::slice::from_ref(&arr), vals.len()).unwrap();
        let (want_ids, want_n, want_reps) = reference(&vals);
        assert_eq!(ids, want_ids, "group_ids for {vals:?}");
        assert_eq!(n, want_n, "num_groups for {vals:?}");
        let want_cols = arrow::compute::take(&arr, &UInt32Array::from(want_reps), None).unwrap();
        assert_eq!(&cols[0], &want_cols, "group columns for {vals:?}");
    }

    /// An all-distinct key returns the key columns themselves, and they must equal what the
    /// `take` produced — the short-circuit in [`group_columns`] is only sound because
    /// `reps.len() == num_rows` forces `reps` to be the identity permutation.
    ///
    /// Checked across the paths that reach it by different routes: a plain integer key, a
    /// string key past the short-pack cap, a composite integer key, and the wide packed
    /// composite the H2O six-key group-by takes.
    #[test]
    fn an_all_distinct_key_returns_the_columns_unchanged() {
        let ints: ArrayRef = Arc::new(Int64Array::from(vec![5i64, 9, 1, 7]));
        let longs: ArrayRef = Arc::new(StringArray::from(vec![
            "alpha-value-one",
            "alpha-value-two",
            "alpha-value-three",
            "alpha-value-four",
        ]));
        let more: ArrayRef = Arc::new(Int64Array::from(vec![100i64, 200, 300, 400]));
        for keys in [
            vec![ints.clone()],
            vec![longs.clone()],
            vec![ints.clone(), more.clone()],
            vec![longs.clone(), ints.clone(), more.clone()],
        ] {
            let (ids, n, cols) = assign_groups(&keys, 4).unwrap();
            assert_eq!(ids, vec![0, 1, 2, 3], "every row is its own group");
            assert_eq!(n, 4);
            let identity = UInt32Array::from(vec![0u32, 1, 2, 3]);
            for (got, key) in cols.iter().zip(&keys) {
                let taken = arrow::compute::take(key, &identity, None).unwrap();
                assert_eq!(got, &taken, "short-circuited column differs from the take");
            }
        }
    }

    /// The mirror of the case above: one duplicate makes `reps` shorter than the input, so the
    /// `take` must still run and must still select the *first-seen* row of each group.
    #[test]
    fn one_duplicate_key_still_takes_the_representatives() {
        let arr: ArrayRef = Arc::new(StringArray::from(vec![
            "alpha-value-one",
            "alpha-value-two",
            "alpha-value-one",
        ]));
        let (ids, n, cols) = assign_groups(std::slice::from_ref(&arr), 3).unwrap();
        assert_eq!(ids, vec![0, 1, 0]);
        assert_eq!(n, 2);
        assert_eq!(
            cols[0].len(),
            2,
            "the column must shrink to the group count"
        );
        let want = arrow::compute::take(&arr, &UInt32Array::from(vec![0u32, 1]), None).unwrap();
        assert_eq!(&cols[0], &want);
    }

    /// The packed short-key path must be identical to the general raw multi-key path.
    #[test]
    fn packed_multikey_matches_raw_path() {
        // Two short string keys (the `l_returnflag, l_linestatus` shape → packs) and a case
        // that would alias without the per-column length tag ("a","bc" vs "ab","c").
        let rf: ArrayRef = Arc::new(StringArray::from(vec![
            "A", "AB", "A", "N", "R", "A", "N", "AB",
        ]));
        let ls: ArrayRef = Arc::new(StringArray::from(vec![
            "BC", "C", "BC", "O", "O", "F", "O", "C",
        ]));
        let keys = vec![rf, ls];
        assert!(packed_layout(&keys).is_some(), "short keys must pack");
        let (pids, pn, pcols) = assign_groups(&keys, 8).unwrap();
        let (rids, rn, rcols) = assign_groups_multi_raw(&keys, 8).unwrap();
        assert_eq!(pids, rids, "packed group_ids diverge from raw");
        assert_eq!(pn, rn, "packed num_groups diverge from raw");
        assert_eq!(pcols, rcols, "packed rep columns diverge from raw");
    }

    /// A key past `PACKED_MAX_BYTES` falls back to the raw path and is still correct.
    ///
    /// The fallback boundary moved (16 bytes -> [`PACKED_MAX_BYTES`]) when the wide packed
    /// path landed, so the key here is sized past the *new* cap. The assertion it carries is
    /// the one that has always mattered: a key too wide to pack still groups exactly.
    #[test]
    fn over_wide_multikey_falls_back_and_is_correct() {
        let long: ArrayRef = Arc::new(StringArray::from(vec![
            "this-is-a-very-long-category-value-that-runs-well-past-the-packing-cap-of-64",
            "another-long-one",
            "this-is-a-very-long-category-value-that-runs-well-past-the-packing-cap-of-64",
        ]));
        let k2: ArrayRef = Arc::new(Int64Array::from(vec![1i64, 2, 1]));
        let keys = vec![long, k2];
        assert!(
            packed_layout(&keys).is_none(),
            "key past the cap must not pack"
        );
        let (ids, n, _cols) = assign_groups(&keys, 3).unwrap();
        assert_eq!(ids, vec![0, 1, 0]);
        assert_eq!(n, 2);
    }

    /// A key between 17 and [`PACKED_MAX_BYTES`] bytes takes the wide packed path and agrees
    /// with the raw path it short-circuits — ids, group count, and representative columns.
    ///
    /// Comparing against `assign_groups_multi_raw` directly, rather than against hand-written
    /// expectations, is what makes this an *identity* test: the packed path's whole claim is
    /// that it computes what the raw path computes, only faster.
    #[test]
    fn wide_packed_matches_the_raw_path_it_replaces() {
        let a: ArrayRef = Arc::new(StringArray::from(vec![
            "category-alpha",
            "category-beta",
            "category-alpha",
            "category-beta",
            "category-alpha",
        ]));
        let b: ArrayRef = Arc::new(StringArray::from(vec![
            "region-north",
            "region-south",
            "region-north",
            "region-north",
            "region-south",
        ]));
        let c: ArrayRef = Arc::new(Int64Array::from(vec![7i64, 8, 7, 8, 7]));
        let keys = vec![a, b, c];
        let widths = packed_layout(&keys).expect("must pack under the cap");
        let total: usize = widths.iter().sum();
        assert!(
            (17..=PACKED_MAX_BYTES).contains(&total),
            "want the wide path, got {total} bytes"
        );

        let (want_ids, want_n, want_cols) = assign_groups_multi_raw(&keys, 5).unwrap();
        let (got_ids, got_n, got_cols) = assign_groups(&keys, 5).unwrap();
        assert_eq!(
            got_ids, want_ids,
            "wide packed group ids diverge from the raw path"
        );
        assert_eq!(
            got_n, want_n,
            "wide packed group count diverges from the raw path"
        );
        assert_eq!(
            got_cols, want_cols,
            "wide packed representatives diverge from the raw path"
        );
    }

    /// The H2O `groupby` q10 shape: six columns, three short strings and three `Int64`s.
    ///
    /// This is the key the wide path was written for (42 bytes — past the `u128` cap, inside
    /// [`PACKED_MAX_BYTES`]), so it is pinned explicitly rather than left to the generic case
    /// above. Values repeat so that grouping actually collapses rows.
    #[test]
    fn h2o_six_column_key_packs_and_matches_the_raw_path() {
        let n = 64usize;
        let mk_str = |m: usize| -> ArrayRef {
            Arc::new(StringArray::from(
                (0..n)
                    .map(|i| format!("id{:03}", i % m))
                    .collect::<Vec<_>>(),
            ))
        };
        let mk_int = |m: usize| -> ArrayRef {
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i % m) as i64).collect::<Vec<_>>(),
            ))
        };
        let keys = vec![
            mk_str(3),
            mk_str(4),
            mk_str(5),
            mk_int(3),
            mk_int(4),
            mk_int(5),
        ];
        let widths = packed_layout(&keys).expect("the q10 key must pack");
        let total: usize = widths.iter().sum();
        assert!(
            total > 16 && total <= PACKED_MAX_BYTES,
            "want the wide path, got {total}"
        );

        let (want_ids, want_n, want_cols) = assign_groups_multi_raw(&keys, n).unwrap();
        let (got_ids, got_n, got_cols) = assign_groups(&keys, n).unwrap();
        assert_eq!(got_ids, want_ids);
        assert_eq!(got_n, want_n);
        assert_eq!(got_cols, want_cols);
    }

    /// A short value must not alias a padded longer one in the same slot.
    ///
    /// This is the property the length tag exists for, and the one a fixed-stride pack would
    /// silently break without it: `("ab", "c")` and `("a", "bc")` occupy the same bytes if the
    /// lengths are not written. Both rows are distinct groups.
    #[test]
    fn wide_packed_does_not_alias_across_slot_boundaries() {
        let pad = "-".repeat(20); // push the key past 16 bytes so the wide path is taken
        let a: ArrayRef = Arc::new(StringArray::from(vec![
            format!("ab{pad}"),
            format!("a{pad}"),
            format!("ab{pad}"),
        ]));
        let b: ArrayRef = Arc::new(StringArray::from(vec![
            "c".to_string(),
            "bc".to_string(),
            "c".to_string(),
        ]));
        let keys = vec![a, b];
        let total: usize = packed_layout(&keys).expect("must pack").iter().sum();
        assert!(total > 16, "want the wide path, got {total}");
        let (ids, n, _) = assign_groups(&keys, 3).unwrap();
        assert_eq!(n, 2, "distinct string splits must stay distinct groups");
        assert_eq!(ids, vec![0, 1, 0]);
    }

    /// A dictionary key must group identically to the same column decoded to plain values —
    /// including a NON-canonical dictionary (a repeated value + an unused entry) and nulls.
    #[test]
    fn dictionary_key_matches_decoded() {
        use arrow::array::{DictionaryArray, Int32Array};
        use arrow::datatypes::Int32Type;
        // Dictionary ["A","B","A","C"]: entry 0 and 2 both decode to "A" (non-canonical),
        // entry 3 ("C") is unused. Codes reference A(0), B(1), A-via-2, B, null, C-unused? no —
        // use codes that exercise the duplicate: rows decode to A,B,A,B,null,A.
        let values = StringArray::from(vec!["A", "B", "A", "C"]);
        let keys = Int32Array::from(vec![Some(0), Some(1), Some(2), Some(1), None, Some(0)]);
        let dict = DictionaryArray::<Int32Type>::try_new(keys, Arc::new(values)).unwrap();
        let dict_arr: ArrayRef = Arc::new(dict);
        let plain: ArrayRef =
            arrow::compute::cast(&dict_arr, &arrow::datatypes::DataType::Utf8).unwrap();

        let (dids, dn, dcols) = assign_groups(&[dict_arr], 6).unwrap();
        let (pids, pn, pcols) = assign_groups(&[plain], 6).unwrap();
        // Codes 0 and 2 both mean "A", so rows 0,2,5 share a group despite different codes.
        assert_eq!(dids, pids, "dict group_ids diverge from decoded");
        assert_eq!(dn, pn, "dict num_groups diverge from decoded");
        assert_eq!(dcols, pcols, "dict rep columns diverge from decoded");
    }

    /// A mixed int + short-string composite key packs and stays correct.
    #[test]
    fn packed_mixed_int_and_str() {
        let ints: ArrayRef = Arc::new(Int64Array::from(vec![10i64, 20, 10, 10]));
        let strs: ArrayRef = Arc::new(StringArray::from(vec!["x", "y", "x", "z"]));
        let keys = vec![ints, strs];
        assert!(packed_layout(&keys).is_some());
        let (pids, pn, _) = assign_groups(&keys, 4).unwrap();
        let (rids, rn, _) = assign_groups_multi_raw(&keys, 4).unwrap();
        assert_eq!(pids, rids);
        assert_eq!(pn, rn);
    }

    /// Keys 0..999: dense, so the direct-map path runs.
    #[test]
    fn dense_keys_match_reference() {
        let vals: Vec<Option<i64>> = (0..4000).map(|i| Some(i64::from(i % 1000))).collect();
        check_i64(vals);
    }

    /// Negative keys exercise the `min` offset.
    #[test]
    fn dense_negative_keys_match_reference() {
        let vals: Vec<Option<i64>> = (0..2000).map(|i| Some(i64::from(i % 51) - 25)).collect();
        check_i64(vals);
    }

    /// A single distinct value: span 1.
    #[test]
    fn dense_single_value_matches_reference() {
        check_i64(vec![Some(7); 256]);
    }

    /// A huge, sparse range exceeds the span budget and falls back to the hash path.
    #[test]
    fn sparse_keys_fall_back_and_match_reference() {
        let vals: Vec<Option<i64>> = (0..500).map(|i| Some(i64::from(i) * 1_000_003)).collect();
        check_i64(vals);
    }

    /// Runs of equal keys on the hash path reuse the previous row's id; the reuse must give the
    /// reference's ids exactly, across a null breaking a run, a key recurring after its run
    /// ended, and runs of one.
    #[test]
    fn clustered_sparse_keys_reuse_the_run_and_match_reference() {
        let vals: Vec<Option<i64>> = (0..2000)
            .map(|i: i64| match i % 37 {
                5 | 6 => None,
                // Runs of 1..4 rows over a sparse key, a key revisited every 300 rows.
                _ => Some((i / ((i % 4) + 1)) % 300 * 1_000_003 - 7),
            })
            .collect();
        check_i64(vals.clone());
        // A pure run structure: every key repeated 4 times, consecutively.
        let runs: Vec<Option<i64>> = (0..4000).map(|i: i64| Some((i / 4) * 999_983)).collect();
        check_i64(runs);
        // A key equal to the previous one only across a null — must not merge with the null.
        let across: Vec<Option<i64>> = (0..900)
            .map(|i: i64| {
                if i % 3 == 1 {
                    None
                } else {
                    Some((i / 3) * 1_000_003)
                }
            })
            .collect();
        check_i64(across);
    }

    /// Two far-apart values: span is huge but only 2 groups — must NOT build a giant map.
    #[test]
    fn two_distant_values_fall_back_and_match_reference() {
        let vals: Vec<Option<i64>> = (0..1000)
            .map(|i| Some(if i % 2 == 0 { 0 } else { 1 << 40 }))
            .collect();
        check_i64(vals);
    }

    /// Nulls form one SQL group and keep the hash path.
    #[test]
    fn nullable_keys_match_reference() {
        let vals: Vec<Option<i64>> = (0..600)
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some(i64::from(i % 13))
                }
            })
            .collect();
        check_i64(vals);
    }

    /// `i64::MIN`/`i64::MAX` would overflow the span arithmetic; must fall back, not wrap.
    #[test]
    fn extreme_i64_range_falls_back() {
        check_i64(vec![
            Some(i64::MIN),
            Some(i64::MAX),
            Some(0),
            Some(i64::MIN),
        ]);
    }

    /// `u64` values beyond `isize::MAX` cannot map to an index; must fall back.
    #[test]
    fn huge_u64_keys_fall_back() {
        let vals = vec![u64::MAX, 1, u64::MAX, 2];
        let arr: ArrayRef = Arc::new(UInt64Array::from(vals));
        let (ids, n, _) = assign_groups(&[arr], 4).unwrap();
        assert_eq!(ids, vec![0, 1, 0, 2]);
        assert_eq!(n, 3);
    }

    /// Naive first-seen grouping over composite keys.
    fn reference_multi(rows: &[(i64, i64)]) -> (Vec<u32>, usize) {
        let mut seen: Vec<(i64, i64)> = Vec::new();
        let mut ids = Vec::with_capacity(rows.len());
        for r in rows {
            if let Some(g) = seen.iter().position(|s| s == r) {
                ids.push(g as u32)
            } else {
                ids.push(seen.len() as u32);
                seen.push(*r);
            }
        }
        (ids, seen.len())
    }

    fn check_multi(rows: Vec<(i64, i64)>) {
        let a: ArrayRef = Arc::new(Int64Array::from(
            rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        ));
        let b: ArrayRef = Arc::new(Int64Array::from(
            rows.iter().map(|r| r.1).collect::<Vec<_>>(),
        ));
        let (ids, n, cols) = assign_groups(&[a, b], rows.len()).unwrap();
        let (want_ids, want_n) = reference_multi(&rows);
        assert_eq!(ids, want_ids);
        assert_eq!(n, want_n);
        assert_eq!(cols.len(), 2);
        assert_eq!(cols[0].len(), want_n);
    }

    /// Small ranges in both columns: the dense composite map runs.
    #[test]
    fn dense_two_int_keys_match_reference() {
        let rows: Vec<(i64, i64)> = (0..3000)
            .map(|i| (i64::from(i % 7), i64::from(i % 11)))
            .collect();
        check_multi(rows);
    }

    /// Negative values in both columns exercise the per-column `min` offsets.
    #[test]
    fn dense_two_int_keys_negative_match_reference() {
        let rows: Vec<(i64, i64)> = (0..2000)
            .map(|i| (i64::from(i % 5) - 2, i64::from(i % 9) - 4))
            .collect();
        check_multi(rows);
    }

    /// One wide column makes the product exceed the budget: fall back to the hash path.
    #[test]
    fn sparse_two_int_keys_fall_back_and_match_reference() {
        let rows: Vec<(i64, i64)> = (0..500)
            .map(|i| (i64::from(i) * 7919, i64::from(i % 3)))
            .collect();
        check_multi(rows);
    }

    /// Extreme per-column ranges must not overflow the mixed-radix arithmetic.
    #[test]
    fn extreme_two_int_keys_fall_back() {
        check_multi(vec![(i64::MIN, 0), (i64::MAX, 1), (0, 0), (i64::MIN, 0)]);
    }

    /// A narrower int type takes the same dense path.
    #[test]
    fn dense_i32_keys_match_reference() {
        let vals: Vec<i32> = (0..1000).map(|i| i % 37).collect();
        let arr: ArrayRef = Arc::new(Int32Array::from(vals.clone()));
        let (ids, n, _) = assign_groups(&[arr], vals.len()).unwrap();
        let as_i64: Vec<Option<i64>> = vals.iter().map(|&v| Some(i64::from(v))).collect();
        let (want_ids, want_n, _) = reference(&as_i64);
        assert_eq!(ids, want_ids);
        assert_eq!(n, want_n);
    }

    /// Naive first-seen grouping over strings — the oracle the short-string u64 packing must
    /// reproduce exactly (same ids, same distinct count, same first-seen representatives).
    fn reference_str(vals: &[&str]) -> (Vec<u32>, usize, Vec<String>) {
        let mut seen: Vec<&str> = Vec::new();
        let mut ids = Vec::with_capacity(vals.len());
        for v in vals {
            if let Some(g) = seen.iter().position(|s| s == v) {
                ids.push(g as u32)
            } else {
                ids.push(seen.len() as u32);
                seen.push(v);
            }
        }
        (
            ids,
            seen.len(),
            seen.iter().map(|s| s.to_string()).collect(),
        )
    }

    fn check_str(vals: Vec<&str>) {
        let arr: ArrayRef = Arc::new(StringArray::from(vals.clone()));
        let (ids, n, cols) = assign_groups(&[arr], vals.len()).unwrap();
        let (want_ids, want_n, want_reps) = reference_str(&vals);
        assert_eq!(ids, want_ids, "group_ids for {vals:?}");
        assert_eq!(n, want_n, "group count for {vals:?}");
        let got = cols[0].as_any().downcast_ref::<StringArray>().unwrap();
        let got_reps: Vec<String> = (0..got.len()).map(|i| got.value(i).to_string()).collect();
        assert_eq!(got_reps, want_reps, "reps for {vals:?}");
    }

    /// Low-cardinality single-char keys (the `l_returnflag` / `l_linestatus` shape) take the
    /// short-string fast path and match the byte-slice oracle exactly.
    #[test]
    fn short_string_flags_match_reference() {
        check_str(vec!["A", "N", "R", "A", "R", "N", "A", "A", "R"]);
        check_str(vec!["O", "F", "O", "O", "F"]);
    }

    /// Mixed short lengths (≤ 7 bytes) still pack injectively: `"a"` and `"aa"` and `""` are
    /// distinct groups even though their bytes overlap, because the length is in the key.
    #[test]
    fn short_strings_mixed_lengths_stay_distinct() {
        check_str(vec!["", "a", "aa", "a", "aaa", "", "aa", "b", "ab", "ba"]);
    }

    /// The packing loads 8 bytes per value and masks to its length, so the bytes *after* a
    /// value — the next value's — must never reach its key. Values that are prefixes of their
    /// successors (`"ab"` then `"abc"`), every length 0..=7, and the last values of the buffer
    /// (where the load would overrun and the byte loop takes over), over a fresh array and a
    /// slice of one whose offsets do not start at zero.
    #[test]
    fn short_strings_load_past_their_end_and_mask_it() {
        let alphabet = [
            "", "a", "ab", "abc", "abcd", "abcde", "abcdef", "abcdefg", "b", "ba",
        ];
        let vals: Vec<&str> = (0..300)
            .map(|i| alphabet[(i * 7) % alphabet.len()])
            .collect();
        check_str(vals.clone());
        let arr: ArrayRef = Arc::new(StringArray::from(vals.clone()));
        let sliced = arr.slice(37, 200);
        let (ids, n, _) = assign_groups(&[sliced], 200).unwrap();
        let (want_ids, want_n, _) = reference_str(&vals[37..237]);
        assert_eq!((ids, n), (want_ids, want_n));
    }

    /// A key longer than 7 bytes forces the fallback hash path — which must still be correct.
    #[test]
    fn long_strings_fall_back_and_match_reference() {
        check_str(vec![
            "1-URGENT", "2-HIGH", "1-URGENT", "5-LOW", "2-HIGH", "3-MEDIUM",
        ]);
    }

    /// The packing preserves order-of-first-appearance across a boundary of short and long
    /// values so the two paths never disagree on which representative row is first.
    #[test]
    fn boundary_length_seven_and_eight() {
        check_str(vec!["abcdefg", "abcdefgh", "abcdefg", "abcdefgh"]);
    }

    /// 8-15 byte keys — the ordinary categorical width (ISO codes, SKUs, `YYYY-MM-DD`, short
    /// identifiers) — take the byte-slice hash path, mixed with shorter values that would have
    /// packed. Widening the packing to an `i128` to cover this range was tried and is **1.13x
    /// slower**; see `pack_short_bytes` for the measurement. The coverage is worth keeping
    /// either way: this is the width most real group keys have.
    #[test]
    fn medium_strings_stay_correct_on_the_hash_path() {
        check_str(vec![
            "id0000039083",
            "id0000039084",
            "id0000039083",
            "abcdefgh",
            "abcdefghi",
            "abcdefgh",
            "",
            "abcdefghijklmno", // exactly 15 — the widest the packing takes
            "abcdefghijklmno",
        ]);
    }

    /// Long keys either side of a 16-byte boundary, which is where a wider packing would have
    /// had to give up. Both take the hash path and must group identically to the oracle.
    #[test]
    fn boundary_length_fifteen_and_sixteen() {
        check_str(vec![
            "abcdefghijklmno",
            "abcdefghijklmnop",
            "abcdefghijklmno",
            "abcdefghijklmnop",
        ]);
    }

    /// The H2O db-benchmark's `id3` shape: a 12-byte key at a cardinality high enough that no
    /// dense map applies, so it walks the byte-slice hash table. This is the engine's worst
    /// measured group-by shape against DuckDB (1.7x), which is reason enough to pin it.
    #[test]
    fn h2o_shaped_medium_key_matches_reference() {
        let vals: Vec<String> = (0..400).map(|i| format!("id{:010}", i % 97)).collect();
        check_str(vals.iter().map(String::as_str).collect());
    }

    /// Two single-byte string keys (the `GROUP BY l_returnflag, l_linestatus` shape) take the
    /// tight all-single-byte pack and match a naive two-column first-seen oracle exactly.
    #[test]
    fn two_single_byte_keys_match_reference() {
        let flags = vec!["A", "N", "R", "A", "R", "N", "A", "A", "R", "N"];
        let stat = vec!["O", "F", "O", "F", "O", "O", "O", "F", "F", "F"];
        let a: ArrayRef = Arc::new(StringArray::from(flags.clone()));
        let b: ArrayRef = Arc::new(StringArray::from(stat.clone()));
        let (ids, n, cols) = assign_groups(&[a, b], flags.len()).unwrap();
        // Oracle: first-seen grouping over the (flag, status) pairs.
        let mut seen: Vec<(&str, &str)> = Vec::new();
        let mut want_ids = Vec::new();
        for (f, s) in flags.iter().zip(&stat) {
            if let Some(g) = seen.iter().position(|p| p == &(*f, *s)) {
                want_ids.push(g as u32)
            } else {
                want_ids.push(seen.len() as u32);
                seen.push((f, s));
            }
        }
        assert_eq!(ids, want_ids);
        assert_eq!(n, seen.len());
        let gf = cols[0].as_any().downcast_ref::<StringArray>().unwrap();
        let gs = cols[1].as_any().downcast_ref::<StringArray>().unwrap();
        let got: Vec<(String, String)> = (0..gf.len())
            .map(|i| (gf.value(i).to_string(), gs.value(i).to_string()))
            .collect();
        let want: Vec<(String, String)> = seen
            .iter()
            .map(|(f, s)| (f.to_string(), s.to_string()))
            .collect();
        assert_eq!(got, want);
    }

    /// A single `Float64` key groups on canonical bits: `-0.0` and `0.0` are one group, all NaNs
    /// are one group (SQL/DuckDB semantics), and distinct finite values stay distinct.
    #[test]
    fn float_key_canonicalizes_zero_and_nan() {
        use arrow::array::Float64Array;
        let vals = vec![0.0, -0.0, f64::NAN, f64::NAN, 1.5, 0.0];
        let arr: ArrayRef = Arc::new(Float64Array::from(vals));
        let (ids, n, cols) = assign_groups(&[arr], 6).unwrap();
        // Expected first-seen groups: 0.0(g0), -0.0→g0, NaN(g1), NaN→g1, 1.5(g2), 0.0→g0.
        assert_eq!(ids, vec![0, 0, 1, 1, 2, 0]);
        assert_eq!(n, 3);
        let reps = cols[0].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(reps.value(0), 0.0);
        assert!(reps.value(1).is_nan());
        assert_eq!(reps.value(2), 1.5);
    }

    /// A composite key mixing an int and a float takes the raw multi-key path (float included)
    /// and groups `(int, float)` tuples canonically — `(1, -0.0)` and `(1, 0.0)` are one group.
    #[test]
    fn int_plus_float_key_groups_canonically() {
        use arrow::array::Float64Array;
        let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 1, 2, 1, 2]));
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![-0.0, 0.0, 3.0, 0.0, 3.0]));
        let (ids, n, _) = assign_groups(&[ints, floats], 5).unwrap();
        // (1,-0.0)=g0, (1,0.0)→g0, (2,3.0)=g1, (1,0.0)→g0, (2,3.0)→g1.
        assert_eq!(ids, vec![0, 0, 1, 0, 1]);
        assert_eq!(n, 2);
    }

    /// A single-byte key mixed with a longer key falls back to the packed/raw path (the tight
    /// all-single-byte pack declines), and the result is still correct.
    #[test]
    fn single_byte_plus_long_key_falls_back() {
        let a: ArrayRef = Arc::new(StringArray::from(vec!["A", "N", "A", "N"]));
        let b: ArrayRef = Arc::new(StringArray::from(vec!["xx", "yy", "xx", "zz"]));
        let (ids, n, _) = assign_groups(&[a, b], 4).unwrap();
        assert_eq!(ids, vec![0, 1, 0, 2]);
        assert_eq!(n, 3);
    }

    /// The group-table capacity hint sizes a per-morsel call at its exact row count and only
    /// bounds the whole-relation ones. Pinning both sides matters because the two regressions
    /// this constant sits between are opposite: sizing at `num_rows` costs a whole-relation
    /// `GROUP BY` its cache residency, and sizing *under* a morsel's row count costs a
    /// high-cardinality morsel a rehash cascade.
    #[test]
    fn group_table_capacity_bounds_only_whole_relation_calls() {
        assert_eq!(group_table_capacity(0), 1, "capacity is never zero");
        for morsel_rows in [1usize, 1024, 16_384, GROUP_TABLE_INITIAL_CAP] {
            assert_eq!(
                group_table_capacity(morsel_rows),
                morsel_rows,
                "a morsel-sized call must keep its exact pre-sizing"
            );
        }
        assert_eq!(group_table_capacity(6_000_000), GROUP_TABLE_INITIAL_CAP);
    }

    /// Capacity is an allocation hint, never a semantic one: a group-by whose distinct count
    /// far exceeds the cap must still assign one id per distinct key, in first-seen order.
    /// This is the case the cap could plausibly break, since it forces the table to grow.
    #[test]
    fn high_cardinality_beyond_the_cap_still_groups_exactly() {
        let n = GROUP_TABLE_INITIAL_CAP * 2 + 3;
        // Each key appears exactly twice, so the distinct count is `n / 2` rounded up and
        // every id must repeat once — a mis-sized table that dropped or aliased an entry
        // would show up as a wrong group count or a broken first-seen order.
        let keys: Vec<i64> = (0..n as i64).map(|i| i / 2).collect();
        let arr: ArrayRef = Arc::new(Int64Array::from(keys));
        let (ids, groups, cols) = assign_groups(&[arr], n).unwrap();
        assert_eq!(groups, n.div_ceil(2));
        assert_eq!(cols[0].len(), groups);
        for (row, id) in ids.iter().enumerate() {
            assert_eq!(
                *id as usize,
                row / 2,
                "first-seen order must survive growth"
            );
        }
    }
    /// The same guarantee for every **composite-key** grouper.
    ///
    /// The test above uses one `Int64` column, which routes to `assign_groups_int` and so
    /// leaves the three multi-key paths — `assign_groups_int64_multi`,
    /// `assign_groups_packed` and `assign_groups_multi_raw` — completely unexercised at a
    /// cardinality high enough to make `GroupGrowth` fire. Those are exactly the paths a
    /// mis-applied `reserve` would corrupt, and a wrong one shows up as a wrong group
    /// count or a broken first-seen order rather than as a crash.
    ///
    /// Ranking a byte column to a dense code must not change a single group.
    ///
    /// It is a *representation* change on the way to the integer grouper — injective per
    /// column, so two rows share a code tuple exactly when they share a value tuple — and the
    /// thing that would make it wrong is a collision between two distinct values. These
    /// shapes are chosen to try to produce one: values that differ only in their last byte,
    /// values that are prefixes of each other, an empty string beside a non-empty one, and a
    /// column whose cardinality is high enough to abandon ranking mid-column while its
    /// neighbour has already been ranked.
    ///
    /// The oracle is the `RowConverter` path, reached by making one column nullable — that
    /// path is excluded from every raw fast path, so it cannot itself be the thing under
    /// test.
    #[test]
    fn ranking_a_byte_key_reproduces_the_row_encoded_oracle() {
        let n = 4_096usize;
        let shapes: Vec<(&str, Vec<ArrayRef>)> = vec![
            (
                "two low-cardinality strings",
                vec![
                    Arc::new(StringArray::from(
                        (0..n)
                            .map(|i| format!("id{:03}", i % 100))
                            .collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(StringArray::from(
                        (0..n)
                            .map(|i| format!("id{:03}", i % 97))
                            .collect::<Vec<_>>(),
                    )),
                ],
            ),
            (
                "prefixes and an empty value",
                vec![
                    Arc::new(StringArray::from(
                        (0..n)
                            .map(|i| match i % 4 {
                                0 => String::new(),
                                1 => "a".to_string(),
                                2 => "ab".to_string(),
                                _ => "abc".to_string(),
                            })
                            .collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(Int64Array::from(
                        (0..n as i64).map(|i| i % 3).collect::<Vec<_>>(),
                    )),
                ],
            ),
            (
                "a string past the ranking cap beside one inside it",
                vec![
                    Arc::new(StringArray::from(
                        (0..n).map(|i| format!("k{}", i % 8)).collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(StringArray::from(
                        (0..n).map(|i| format!("unique-{i:09}")).collect::<Vec<_>>(),
                    )),
                ],
            ),
        ];

        for (name, cols) in shapes {
            let (ids, groups, out) = assign_groups(&cols, n).unwrap();

            // The oracle: the same keys with a nullable (all-valid) first column, which every
            // raw/packed/ranked path declines, leaving the `RowConverter`.
            let mut oracle_cols = cols.clone();
            oracle_cols[0] = nullable_copy(&cols[0]);
            let (want_ids, want_groups, want_out) = assign_groups(&oracle_cols, n).unwrap();

            assert_eq!(groups, want_groups, "{name}: group count");
            assert_eq!(ids, want_ids, "{name}: per-row group ids");
            assert_eq!(out.len(), want_out.len(), "{name}: key column count");
            for (col, want) in out.iter().zip(&want_out) {
                assert_eq!(col.len(), want.len(), "{name}: representative rows");
            }
        }
    }

    /// A copy of `a` carrying a validity buffer with every row valid — same values, but a
    /// shape the null-free fast paths refuse, so it lands on the row-encoded oracle.
    fn nullable_copy(a: &ArrayRef) -> ArrayRef {
        use arrow::buffer::NullBuffer;
        let data = a
            .to_data()
            .into_builder()
            .nulls(Some(NullBuffer::new_valid(a.len())))
            .build()
            .expect("valid null buffer");
        arrow::array::make_array(data)
    }

    /// Each shape below is built so every key appears exactly twice past the cap, which
    /// pins the group count at `n / 2` and the id of row `r` at `r / 2`.
    #[test]
    fn high_cardinality_composite_keys_still_group_exactly() {
        let n = GROUP_TABLE_INITIAL_CAP * 2 + 3;
        let half: Vec<i64> = (0..n as i64).map(|i| i / 2).collect();

        // Two null-free Int64 columns -> assign_groups_int64_multi.
        let int_multi: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(half.clone())),
            Arc::new(Int64Array::from(
                half.iter().map(|v| v * 7 + 1).collect::<Vec<_>>(),
            )),
        ];
        // Int64 + a short string, which packs into the 16-byte key -> assign_groups_packed.
        let packed: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(half.clone())),
            Arc::new(StringArray::from(
                half.iter()
                    .map(|v| format!("k{}", v % 97))
                    .collect::<Vec<_>>(),
            )),
        ];
        // Int64 + a string too long to pack -> assign_groups_multi_raw.
        let raw: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(half.clone())),
            Arc::new(StringArray::from(
                half.iter()
                    .map(|v| format!("a-considerably-longer-key-value-{v:012}"))
                    .collect::<Vec<_>>(),
            )),
        ];

        for (name, cols) in [
            ("int64_multi", int_multi),
            ("packed", packed),
            ("raw_multi", raw),
        ] {
            let (ids, groups, out) = assign_groups(&cols, n).unwrap();
            assert_eq!(groups, n.div_ceil(2), "{name}: group count");
            assert_eq!(out[0].len(), groups, "{name}: output length");
            for (row, id) in ids.iter().enumerate() {
                assert_eq!(
                    *id as usize,
                    row / 2,
                    "{name}: first-seen order must survive growth"
                );
            }
        }
    }

    /// Group ids for an arbitrary-width composite `Int64` key, computed the slow obvious way.
    fn reference_wide(rows: &[Vec<i64>]) -> (Vec<u32>, usize) {
        let mut seen: Vec<&Vec<i64>> = Vec::new();
        let mut ids = Vec::with_capacity(rows.len());
        for r in rows {
            if let Some(g) = seen.iter().position(|s| *s == r) {
                ids.push(g as u32);
            } else {
                ids.push(seen.len() as u32);
                seen.push(r);
            }
        }
        (ids, seen.len())
    }

    /// The composite-integer **hash** path must agree with the oracle at every column count.
    ///
    /// The two-column tests above are not enough for it: the hash is now built one column at
    /// a time, folding each column into a running per-row value, so the column count is the
    /// variable that decides whether the fold is applied the right number of times and in the
    /// right order. A combine step that dropped or double-counted a column would still group
    /// two-column keys correctly and would corrupt every wider one.
    ///
    /// `spread` pushes each column's value range past the dense-map budget so these take the
    /// hash path rather than the mixed-radix direct map; `dense_wide_int_keys_match_reference`
    /// covers the other branch.
    #[test]
    fn wide_int_keys_on_the_hash_path_match_reference() {
        for ncols in 2..=6usize {
            let rows: Vec<Vec<i64>> = (0..4000i64)
                .map(|i| {
                    (0..ncols as i64)
                        .map(|c| ((i + c) % (7 + c)) * 100_003)
                        .collect()
                })
                .collect();
            let cols: Vec<ArrayRef> = (0..ncols)
                .map(|c| {
                    Arc::new(Int64Array::from(
                        rows.iter().map(|r| r[c]).collect::<Vec<_>>(),
                    )) as ArrayRef
                })
                .collect();
            let (ids, n, out) = assign_groups(&cols, rows.len()).unwrap();
            let (want_ids, want_n) = reference_wide(&rows);
            assert_eq!(ids, want_ids, "{ncols} columns: group ids");
            assert_eq!(n, want_n, "{ncols} columns: group count");
            assert_eq!(out.len(), ncols);
            assert_eq!(out[0].len(), want_n);
        }
    }

    /// The same widths through the dense mixed-radix map, so the column-count sweep covers
    /// both branches of the composite-integer decision rather than only the one it reaches
    /// by default.
    #[test]
    fn dense_wide_int_keys_match_reference() {
        for ncols in 2..=5usize {
            let rows: Vec<Vec<i64>> = (0..4000i64)
                .map(|i| (0..ncols as i64).map(|c| (i + c) % (3 + c)).collect())
                .collect();
            let cols: Vec<ArrayRef> = (0..ncols)
                .map(|c| {
                    Arc::new(Int64Array::from(
                        rows.iter().map(|r| r[c]).collect::<Vec<_>>(),
                    )) as ArrayRef
                })
                .collect();
            let (ids, n, _out) = assign_groups(&cols, rows.len()).unwrap();
            let (want_ids, want_n) = reference_wide(&rows);
            assert_eq!(ids, want_ids, "{ncols} columns: group ids");
            assert_eq!(n, want_n, "{ncols} columns: group count");
        }
    }

    /// `dense_multi_span` stops scanning at the column that proves the key cannot be dense.
    ///
    /// The decision it returns is what the grouping is held to elsewhere; this pins the
    /// *early exit* itself, because the exit is invisible in a result — a key that declines
    /// after one column and one that declines after four produce identical group ids, and
    /// only the columns scanned differ. Asserted on the returned spans, which an exit
    /// truncates.
    #[test]
    fn dense_multi_span_stops_at_the_column_that_blows_the_budget() {
        let n = 2048;
        let narrow = Int64Array::from((0..n as i64).map(|i| i % 4).collect::<Vec<_>>());
        // Alone, this column's range is far past any budget, so the product cannot recover.
        let wide = Int64Array::from((0..n as i64).map(|i| i * 1_000_003).collect::<Vec<_>>());

        // Wide column first: the scan gives up having measured exactly one column.
        assert!(dense_multi_span(&[&wide, &narrow, &narrow], n).is_none());
        // Narrow columns only: every column is measured and the key is eligible.
        let (lows, strides, span) = dense_multi_span(&[&narrow, &narrow, &narrow], n)
            .expect("three narrow columns fit the budget");
        assert_eq!(lows.len(), 3);
        assert_eq!(strides, vec![16, 4, 1]);
        assert_eq!(span, 64);
        // And an eligible prefix followed by a wide column still declines.
        assert!(dense_multi_span(&[&narrow, &wide], n).is_none());
    }

    /// `GroupGrowth` must stay inert for the low-cardinality shape `group_table_capacity`
    /// is tuned for, and fire exactly once for the near-unique shape it exists to rescue.
    /// This is asserted on the policy rather than on wall-clock, because the cascade it
    /// removes is worth only a few percent — small enough that a timing test on a shared
    /// box would assert noise.
    #[test]
    fn group_growth_fires_once_and_only_for_high_cardinality() {
        let rows = 4_000_000;

        // Low cardinality: the group count never reaches the initial capacity, so no
        // reserve is ever requested and the tuned sizing is untouched.
        let mut low = GroupGrowth::new(rows);
        for i in 0..1000 {
            assert_eq!(low.extra_capacity(i, i / 100), None);
        }

        // Near-unique: once the table fills, one reserve projects the observed density
        // (here 1 group per row) across the whole relation.
        let mut high = GroupGrowth::new(rows);
        let trigger = group_table_capacity(rows);
        assert_eq!(
            high.extra_capacity(trigger - 2, trigger - 1),
            None,
            "not yet full"
        );
        let extra = high
            .extra_capacity(trigger - 1, trigger)
            .expect("must fire when full");
        assert_eq!(extra, rows - trigger, "density 1.0 projects to every row");

        // And never again: a later call cannot re-extrapolate from a stale ratio.
        assert_eq!(
            high.extra_capacity(rows - 1, rows),
            None,
            "fires at most once"
        );
    }

    /// The projection is bounded by the row count: no key can produce more groups than
    /// rows, so a noisy prefix can never reserve a table larger than the input.
    #[test]
    fn group_growth_never_projects_past_the_row_count() {
        let rows = 100_000;
        let mut g = GroupGrowth::new(rows);
        let trigger = group_table_capacity(rows);
        if trigger < rows {
            let extra = g
                .extra_capacity(trigger - 1, trigger)
                .expect("fires when full");
            assert!(
                trigger + extra <= rows,
                "projected capacity must not exceed the input"
            );
        }
    }
}

#[cfg(test)]
mod nullable_composite_tests {
    use super::*;
    use arrow::array::StringArray;

    /// Naive first-seen grouping over `Option` tuples: SQL's NULL-groups-together semantics.
    fn reference(rows: &[(Option<&str>, Option<i64>, Option<&str>)]) -> (Vec<u32>, Vec<u32>) {
        let mut seen: Vec<(Option<&str>, Option<i64>, Option<&str>)> = Vec::new();
        let mut reps = Vec::new();
        let ids = rows
            .iter()
            .enumerate()
            .map(|(i, r)| match seen.iter().position(|s| s == r) {
                Some(g) => g as u32,
                None => {
                    seen.push(*r);
                    reps.push(i as u32);
                    (seen.len() - 1) as u32
                }
            })
            .collect();
        (ids, reps)
    }

    #[test]
    fn a_nullable_composite_key_groups_like_sql_and_avoids_the_row_encoder() {
        let mut rows = Vec::new();
        for i in 0..3_000_i64 {
            let a = if i % 7 == 0 {
                None
            } else {
                Some(["x", "y", "", "zz"][(i % 4) as usize])
            };
            let b = if i % 11 == 0 { None } else { Some(i % 5 - 2) };
            let c = if i % 13 == 0 {
                None
            } else {
                Some(["p", "q"][(i % 2) as usize])
            };
            rows.push((a, b, c));
        }
        let keys: Vec<ArrayRef> = vec![
            Arc::new(rows.iter().map(|r| r.0).collect::<StringArray>()),
            Arc::new(rows.iter().map(|r| r.1).collect::<Int64Array>()),
            Arc::new(rows.iter().map(|r| r.2).collect::<StringArray>()),
        ];
        // The fast path must actually engage for this shape.
        assert!(nullable_codes(&keys, rows.len()).is_some());
        let (ids, n, cols) = assign_groups(&keys, rows.len()).unwrap();
        let (want_ids, want_reps) = reference(&rows);
        assert_eq!(ids, want_ids);
        assert_eq!(n, want_reps.len());
        let want_first =
            arrow::compute::take(&keys[1], &UInt32Array::from(want_reps), None).unwrap();
        assert_eq!(cols[1].as_ref(), want_first.as_ref());
    }

    #[test]
    fn an_empty_string_is_not_null() {
        let keys: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec![Some(""), None, Some(""), None])),
            Arc::new(Int64Array::from(vec![1, 1, 1, 1])),
        ];
        let (ids, n, _) = assign_groups(&keys, 4).unwrap();
        assert_eq!((ids, n), (vec![0, 1, 0, 1], 2));
    }

    #[test]
    fn a_null_int_is_not_zero() {
        let keys: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(0), None, Some(0), None])),
            Arc::new(StringArray::from(vec!["a", "a", "a", "a"])),
        ];
        let (ids, n, _) = assign_groups(&keys, 4).unwrap();
        assert_eq!((ids, n), (vec![0, 1, 0, 1], 2));
    }
}
