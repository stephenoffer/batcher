//! Streaming broadcast probe — build the hash table once, probe one morsel at a time.
//!
//! The broadcast join replicates a small build side and probes a large one. Until now the
//! executor had to concatenate the *whole* probe relation into a single `RecordBatch`
//! first, because [`super::broadcast_hash_join_indices`] slices it by absolute row range.
//! On a 60M-row `lineitem` that copy is gigabytes of pure overhead, it is the largest
//! single allocation in the query, and it is exactly what the engine's own performance rule
//! forbids: *"don't introduce whole-relation materialization where a streaming / morsel path
//! is possible."* It also puts every `Utf8` column at risk of Arrow's 2 GiB 32-bit-offset
//! ceiling.
//!
//! It is possible. [`JoinTable::build`] reads only the build side, so the table can be built
//! once and then probed with a *different* left side per call — one morsel at a time, across
//! cores, with each morsel's output gathered from that morsel alone. The emitted left indices
//! are morsel-local, which is precisely what the caller's `take`-based gather wants.
//!
//! **Identical to the materialized path.** Morsels are contiguous, in-order row ranges of the
//! probe relation, so probing them in order emits the same rows in the same order as slicing
//! the concatenated batch by row range. The build table, hash state, and probe loop are the
//! same code.
//!
//! Restricted to what is provably safe to do per morsel:
//!
//! * **Left-driven join types only** (`Inner`/`Left`/`Semi`/`Anti`). Each probe row lands in
//!   exactly one morsel and no build-side-unmatched rows are emitted, so morsels are
//!   independent. `Right`/`Full` must reconcile unmatched build rows across every morsel and
//!   keep the materialized path.
//! * **Integer keys** (any number of `Int64` columns — the analytical join shape after the FFI
//!   boundary normalizes narrow integers), **or one byte column** (`Utf8`/`LargeUtf8`/
//!   `Binary`/`LargeBinary`), **or any other key `RowConverter` encodes** (a mix of integers
//!   and strings, a float, a dictionary). A row-encoded key keeps one converter for the build
//!   side and every morsel, and encodes the build once: falling back instead joined each
//!   streamed chunk against the whole build side, re-encoding it every time — 44% of TPC-DS q85
//!   at sf10, whose last join keys `customer_demographics` on its id and two strings. Keys are
//!   decoded from dictionaries and their floats canonicalized first, as the materialized join
//!   does, so the two agree on which keys are equal. A single byte
//!   column needs no converter at all, because [`super::BytesKeys`] hashes and compares the
//!   raw value bytes and carries no cross-morsel state. Restricting this to integers was
//!   therefore stronger than its own reason, and it was expensive: a string-keyed join to a
//!   small build fell through to the *partitioned* path, which shuffles both sides. Measured
//!   on H2O `join` q4's shape — 10 M rows probing 10 k — the same join cost 8x the CPU of the
//!   `int32` key the labels mirror.
//!
//! [`BroadcastProbe::new`] returns `None` for anything else, and the caller keeps its old
//! path. Nothing silently changes shape.

use arrow::array::ArrayRef;
use arrow::datatypes::DataType;
use arrow::row::{RowConverter, Rows, SortField};

use super::{
    null_mask, use_probe_bloom_with, BytesKeys, I64Keys, I64x2Keys, I64xNKeys, JoinIndices,
    JoinTable, JoinType, RowKeys,
};

/// The build-side key shape a [`BroadcastProbe`] was built for. Each morsel's probe keys
/// must present the same shape, which they do — both sides come from the same plan node.
#[derive(Clone, PartialEq, Eq, Debug)]
enum KeyShape {
    /// One `Int64` column.
    I64,
    /// Two `Int64` columns.
    I64x2,
    /// Three or more `Int64` columns, carrying how many — a probe morsel presenting a
    /// *different* count is a different shape and must be refused, not silently truncated.
    I64xN(usize),
    /// One byte column, carrying its exact `DataType`.
    ///
    /// The type is part of the shape rather than just the offset width, because
    /// [`super::BytesKeys`] requires both sides to carry the *same* byte type: a `Utf8` build
    /// probed by a `Binary` morsel must be refused here, not compared as raw bytes.
    Bytes(arrow::datatypes::DataType),
    /// Any other key `RowConverter` encodes, carrying each column's type after its
    /// dictionary is decoded: the build and every morsel must encode through one converter.
    Rows(Vec<DataType>),
}

impl KeyShape {
    /// The shape of `keys`, or `None` if it is not a streamable fast-path shape.
    fn of(keys: &[ArrayRef]) -> Option<Self> {
        use arrow::datatypes::DataType;
        if keys.is_empty() {
            return None;
        }
        if keys.iter().all(|k| k.data_type() == &DataType::Int64) {
            return match keys.len() {
                1 => Some(Self::I64),
                2 => Some(Self::I64x2),
                n => Some(Self::I64xN(n)),
            };
        }
        if keys.len() == 1 && is_byte_key(keys[0].data_type()) {
            return Some(Self::Bytes(keys[0].data_type().clone()));
        }
        row_types(keys.iter().map(|k| k.data_type())).map(Self::Rows)
    }
}

/// The types `keys` encode as rows, after decoding dictionaries, or `None` if `RowConverter`
/// cannot encode one of them.
fn row_types<'a>(keys: impl Iterator<Item = &'a DataType>) -> Option<Vec<DataType>> {
    let types: Vec<DataType> = keys
        .map(|t| match t {
            DataType::Dictionary(_, value) => value.as_ref().clone(),
            other => other.clone(),
        })
        .collect();
    let fields: Vec<SortField> = types.iter().map(|t| SortField::new(t.clone())).collect();
    (!types.is_empty() && RowConverter::supports_fields(&fields)).then_some(types)
}

/// `keys` encoded through `converter`, decoded and float-canonicalized first exactly as
/// `hash_join_indices_impl` prepares them, or `None` if encoding fails.
fn encode(keys: &[ArrayRef], converter: &RowConverter) -> Option<Rows> {
    let decoded = crate::keys::decode_dict_keys(keys);
    let keys: &[ArrayRef] = decoded.as_deref().unwrap_or(keys);
    let canon = crate::keys::canonicalize_float_keys(keys);
    let keys: &[ArrayRef] = canon.as_deref().unwrap_or(keys);
    converter.convert_columns(keys).ok()
}

/// Whether a type is a byte array [`super::BytesKeys`] serves.
fn is_byte_key(dt: &arrow::datatypes::DataType) -> bool {
    use arrow::datatypes::DataType;
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
    )
}

/// Whether a join type emits each probe row independently of the others, so a morsel can be
/// probed on its own. `Right`/`Full` must emit build rows nothing matched, which is only
/// knowable after every morsel has been seen.
fn is_probe_driven(join_type: JoinType) -> bool {
    matches!(
        join_type,
        JoinType::Inner | JoinType::Left | JoinType::Semi | JoinType::Anti
    )
}

/// Whether [`BroadcastProbe`] can serve this join — answerable from the build side's *schema
/// and row count alone*, before anything is concatenated.
///
/// [`BroadcastProbe::new`] re-checks all of this and returns `None` if it disagrees; this
/// exists so a caller weighing the streaming path against a shuffle can find out **without
/// first paying to materialize the build side**. The conditions are the module's: a
/// probe-driven join type, `Int64` key columns, and a build that stays under the cache-radix
/// cliff.
#[must_use]
pub fn streaming_supported(
    join_type: JoinType,
    key_types: &[&arrow::datatypes::DataType],
    build_rows: usize,
) -> bool {
    streaming_shape_supported(join_type, key_types)
        && build_rows <= super::RADIX_MIN_BUILD_ROWS_BROADCAST
}

/// Whether [`BroadcastProbe`] can serve this join **at all**, ignoring how big the build is.
///
/// The capability half of [`streaming_supported`], split out because the two halves answer
/// different kinds of question and only one of them is a preference. A `Right`/`Full` join or an
/// unsupported key shape *cannot* be probed morsel by morsel — no caller may proceed. The row
/// ceiling is a **cost** comparison against the partitioned radix join, and a caller whose real
/// alternative is something else entirely is not entitled to that answer (the same distinction
/// [`BroadcastProbe::over_any_build`] draws for the fused-aggregate path).
#[must_use]
pub fn streaming_shape_supported(
    join_type: JoinType,
    key_types: &[&arrow::datatypes::DataType],
) -> bool {
    use arrow::datatypes::DataType;
    let streamable_shape = !key_types.is_empty()
        && (key_types.iter().all(|t| *t == &DataType::Int64)
            || (key_types.len() == 1 && is_byte_key(key_types[0]))
            || row_types(key_types.iter().copied()).is_some());
    is_probe_driven(join_type) && streamable_shape
}

/// A hash table over a broadcast build side, ready to be probed morsel by morsel.
pub struct BroadcastProbe {
    table: JoinTable,
    build_keys: Vec<ArrayRef>,
    shape: KeyShape,
    join_type: JoinType,
    /// For [`KeyShape::Rows`]: the one converter, and the build side encoded through it.
    rows: Option<(RowConverter, Rows)>,
}

impl BroadcastProbe {
    /// Build the table over `build_keys`, or `None` when this join cannot be streamed
    /// (see the module docs) and the caller should keep its materialized path.
    ///
    /// `probe_rows` is the probe relation's *total* row count across all its morsels; it
    /// decides whether the probe-side bloom pre-filter pays for itself, exactly as the
    /// materialized path decides it.
    pub fn new(
        build_keys: &[ArrayRef],
        join_type: JoinType,
        probe_rows: usize,
        bloom_fp_rate: f64,
        bloom_min_build_rows: usize,
    ) -> Option<Self> {
        let build_rows = build_keys.first().map_or(0, |a| a.len());
        // A build past the cache-radix floor belongs on the partitioned path, whose
        // per-partition table stays cache-resident. Streaming would probe one flat table
        // that no longer fits L3 and pay a miss per probe row — the very cliff
        // `RADIX_MIN_BUILD_ROWS_BROADCAST` exists to avoid. Those joins keep the
        // materialized radix path, whose probe-side concatenation the partition pass needs
        // anyway (it addresses probe rows by absolute index).
        if build_rows > super::RADIX_MIN_BUILD_ROWS_BROADCAST {
            return None;
        }
        Self::over_any_build(
            build_keys,
            join_type,
            probe_rows,
            bloom_fp_rate,
            bloom_min_build_rows,
        )
    }

    /// [`BroadcastProbe::new`] **without** the cache ceiling on the build side.
    ///
    /// The ceiling in `new` compares a flat probe against the *partitioned* join and is right
    /// for that comparison: past L3, one shared table pays a cache miss per probe row where the
    /// radix path keeps each partition resident.
    ///
    /// A caller that is **fusing an aggregate onto the probe** is not making that comparison.
    /// Its alternative is not a partitioned probe, it is materializing the join's entire output
    /// and taking a second pass over it to group — and that output is the largest thing in the
    /// query. On the sf10 `lineitem ⋈ orders` group-by, declining here produced a 2.0 GB
    /// intermediate and a separate 60M-row grouping pass; the cache misses a flat probe pays are
    /// bounded by the build side, which is smaller than the output it avoids writing.
    ///
    /// So this is not "ignore the ceiling", it is "the ceiling answers a question this caller is
    /// not asking". Everything else `new` checks — a probe-driven join type, a supported key
    /// shape — still applies, and the table, the probe loop and the emitted rows are identical.
    pub fn over_any_build(
        build_keys: &[ArrayRef],
        join_type: JoinType,
        probe_rows: usize,
        bloom_fp_rate: f64,
        bloom_min_build_rows: usize,
    ) -> Option<Self> {
        if !is_probe_driven(join_type) {
            return None;
        }
        let shape = KeyShape::of(build_keys)?;
        let build_rows = build_keys.first().map_or(0, |a| a.len());
        let build_null = null_mask(build_keys, build_rows);
        let use_bloom = use_probe_bloom_with(build_rows, probe_rows, bloom_min_build_rows);
        // The build loop reads only the right side of a `JoinKeys`, so the left may be the
        // build itself: no probe rows exist yet.
        let mut rows = None;
        let table = match &shape {
            KeyShape::Rows(types) => {
                let fields = types.iter().map(|t| SortField::new(t.clone())).collect();
                let converter = RowConverter::new(fields).ok()?;
                let encoded = encode(build_keys, &converter)?;
                let keys = RowKeys {
                    right: &encoded,
                    left: &encoded,
                };
                let table =
                    JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate);
                rows = Some((converter, encoded));
                table
            }
            KeyShape::I64 => {
                let keys = I64Keys::try_new(build_keys, build_keys)?;
                JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate)
            }
            KeyShape::I64x2 => {
                let keys = I64x2Keys::try_new(build_keys, build_keys)?;
                JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate)
            }
            KeyShape::I64xN(_) => {
                let keys = I64xNKeys::try_new(build_keys, build_keys)?;
                JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate)
            }
            // The two offset widths are separate instantiations; exactly one downcasts, and
            // the probe below re-derives the same one from the same build type, so the table
            // is always probed with the representation it was hashed with.
            KeyShape::Bytes(_) => {
                if let Some(keys) = BytesKeys::<i32>::try_new(build_keys, build_keys) {
                    JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate)
                } else {
                    let keys = BytesKeys::<i64>::try_new(build_keys, build_keys)?;
                    JoinTable::build(&keys, build_rows, &build_null, use_bloom, bloom_fp_rate)
                }
            }
        };
        Some(Self {
            table,
            build_keys: build_keys.to_vec(),
            shape,
            join_type,
            rows,
        })
    }

    /// Heap bytes the built table holds — head slots, chain array and probe filter.
    ///
    /// A caller that keeps several of these resident (the streaming executor prepares one per
    /// join before it runs anything) needs this to budget them; the build *relation* it
    /// already measures is only about half of what a large join holds.
    pub fn heap_bytes(&self) -> usize {
        self.table.heap_bytes() + self.rows.as_ref().map_or(0, |(_, rows)| rows.size())
    }

    /// Whether `probe_keys` present the same key shape the table was built for.
    ///
    /// Every morsel of a relation shares one schema, so the caller checks this once against
    /// the first morsel and can then treat [`Self::probe`] as infallible for the rest.
    pub fn accepts(&self, probe_keys: &[ArrayRef]) -> bool {
        KeyShape::of(probe_keys).as_ref() == Some(&self.shape)
    }

    /// The table's probe over every row of one morsel, through whichever key accessor its
    /// shape needs -- the one step every arm of [`Self::probe`] shares.
    fn probe_with<K: super::JoinKeys>(
        &self,
        keys: &K,
        rows: usize,
        probe_null: Option<&[bool]>,
        left: &mut super::IndexBuf,
        right: &mut super::IndexBuf,
    ) {
        self.table
            .probe_range(keys, 0..rows, probe_null, self.join_type, left, right, None);
    }

    /// Probe one morsel. `left` indices are **local to `probe_keys`**; `right` indices are
    /// absolute into the build side. `None` when the morsel's key shape disagrees with the
    /// build's — check once with [`Self::accepts`].
    pub fn probe(&self, probe_keys: &[ArrayRef]) -> Option<JoinIndices> {
        if KeyShape::of(probe_keys)? != self.shape {
            return None;
        }
        let rows = probe_keys.first().map_or(0, |a| a.len());
        // Build the null mask only when a probe key actually carries nulls. This runs once per
        // morsel — hundreds of times per join — and a foreign-key probe (`l_orderkey`, never
        // null) hits the `None` arm, skipping a 16 KB `vec![false; 16384]` allocate-and-zero
        // that `probe_range` would only ever read as `false`.
        //
        // `logical_null_count`, not `null_count`: an all-null column is arrow's `Null` type,
        // which holds no validity buffer, so `null_count()` reports **0** for a column in
        // which every value is null. This guard then skipped the mask and the probe matched
        // null against null — a cartesian product where SQL requires no rows. The fast path
        // is unchanged: for an array with a validity buffer `logical_nulls` hands back that
        // same buffer, so a never-null foreign key still allocates nothing.
        let probe_null = (probe_keys.iter().any(|k| k.logical_null_count() != 0))
            .then(|| null_mask(probe_keys, rows));
        let mut left = super::IndexBuf::with_capacity(rows);
        let mut right = super::IndexBuf::with_capacity(rows);
        match &self.shape {
            KeyShape::Rows(_) => {
                let (converter, build) = self.rows.as_ref()?;
                let probed = encode(probe_keys, converter)?;
                let keys = RowKeys {
                    right: build,
                    left: &probed,
                };
                self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
            }
            KeyShape::I64 => {
                let keys = I64Keys::try_new(probe_keys, &self.build_keys)?;
                self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
            }
            KeyShape::I64x2 => {
                let keys = I64x2Keys::try_new(probe_keys, &self.build_keys)?;
                self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
            }
            KeyShape::I64xN(_) => {
                let keys = I64xNKeys::try_new(probe_keys, &self.build_keys)?;
                self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
            }
            KeyShape::Bytes(_) => {
                if let Some(keys) = BytesKeys::<i32>::try_new(probe_keys, &self.build_keys) {
                    self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
                } else {
                    let keys = BytesKeys::<i64>::try_new(probe_keys, &self.build_keys)?;
                    self.probe_with(&keys, rows, probe_null.as_deref(), &mut left, &mut right);
                }
            }
        }
        Some(JoinIndices {
            left: left.finish(),
            right: right.finish(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use std::sync::Arc;

    fn i64s(v: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(v.to_vec()))
    }

    /// Probing the morsels of a relation, in order, reproduces exactly what probing the
    /// whole concatenated relation does — same pairs, same order. This is the invariant the
    /// streaming path rests on.
    #[test]
    fn morsel_by_morsel_matches_the_whole_relation() {
        let build = vec![i64s(&[1, 2, 3])];
        let whole = vec![i64s(&[3, 1, 9, 2, 1])];
        let morsels = [vec![i64s(&[3, 1])], vec![i64s(&[9, 2, 1])]];

        let probe = BroadcastProbe::new(&build, JoinType::Inner, 5, 0.01, 1 << 16).unwrap();
        let all = probe.probe(&whole).unwrap();

        let mut left: Vec<Option<u32>> = Vec::new();
        let mut right: Vec<Option<u32>> = Vec::new();
        let mut base = 0u32;
        for morsel in &morsels {
            let part = probe.probe(morsel).unwrap();
            // A morsel's left indices are local; shift them to compare against the whole.
            left.extend(part.left.iter().map(|l| l.map(|v| v + base)));
            right.extend(part.right.iter());
            base += morsel[0].len() as u32;
        }
        assert_eq!(left, all.left.iter().collect::<Vec<_>>());
        assert_eq!(right, all.right.iter().collect::<Vec<_>>());
    }

    /// A two-column integer key streams too (TPC-H Q9's `partsupp ⋈ lineitem` shape).
    #[test]
    fn composite_integer_keys_stream() {
        let build = vec![i64s(&[1, 1, 2]), i64s(&[7, 8, 7])];
        let whole = vec![i64s(&[1, 2, 1]), i64s(&[8, 7, 9])];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 3, 0.01, 1 << 16).unwrap();
        let idx = probe.probe(&whole).unwrap();
        // (1,8) matches build row 1; (2,7) matches build row 2; (1,9) matches nothing.
        assert_eq!(idx.left.iter().collect::<Vec<_>>(), vec![Some(0), Some(1)]);
        assert_eq!(idx.right.iter().collect::<Vec<_>>(), vec![Some(1), Some(2)]);
    }

    /// The `(left, right)` pairs of a join, sorted: the comparison against the materialized
    /// join, which may emit them in a different order.
    fn pairs(idx: &JoinIndices) -> Vec<(Option<u32>, Option<u32>)> {
        let mut out: Vec<_> = idx.left.iter().zip(idx.right.iter()).collect();
        out.sort_unstable();
        out
    }

    /// Probing morsel by morsel through a row-encoded key: the build side encoded once, each
    /// morsel through the same converter, equal to the materialized join on the whole probe.
    fn rows_match_materialized(build: &[ArrayRef], whole: &[ArrayRef], split: usize) {
        for join_type in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Semi,
            JoinType::Anti,
        ] {
            let probe = BroadcastProbe::new(build, join_type, whole[0].len(), 0.01, 1 << 16)
                .expect("a row-encodable key streams");
            assert!(
                matches!(probe.shape, KeyShape::Rows(_)),
                "{:?}",
                probe.shape
            );
            let want = super::super::hash_join_indices(whole, build, join_type).expect("join");
            let mut left: Vec<Option<u32>> = Vec::new();
            let mut right: Vec<Option<u32>> = Vec::new();
            for (base, len) in [(0, split), (split, whole[0].len() - split)] {
                let morsel: Vec<ArrayRef> = whole.iter().map(|c| c.slice(base, len)).collect();
                assert!(probe.accepts(&morsel));
                let part = probe.probe(&morsel).expect("same shape");
                left.extend(part.left.iter().map(|l| l.map(|v| v + base as u32)));
                right.extend(part.right.iter());
            }
            let got = JoinIndices {
                left: left.into_iter().collect(),
                right: right.into_iter().collect(),
            };
            assert_eq!(pairs(&got), pairs(&want), "{join_type:?}");
        }
    }

    /// An integer and two strings, TPC-DS q85's `customer_demographics` key, with NULL keys
    /// on both sides (which never match) and a repeated build key.
    #[test]
    fn mixed_integer_and_string_keys_stream() {
        use arrow::array::StringArray;
        let s = |v: &[Option<&str>]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
        let n = |v: &[Option<i64>]| -> ArrayRef { Arc::new(Int64Array::from(v.to_vec())) };
        let build = vec![
            n(&[Some(1), Some(2), Some(2), None, Some(3)]),
            s(&[Some("M"), Some("S"), Some("S"), Some("M"), None]),
            s(&[
                Some("College"),
                Some("2 yr"),
                Some("2 yr"),
                Some("College"),
                Some("x"),
            ]),
        ];
        let whole = vec![
            n(&[Some(2), Some(1), None, Some(1), Some(3), Some(2)]),
            s(&[Some("S"), Some("M"), Some("M"), Some("S"), None, Some("S")]),
            s(&[
                Some("2 yr"),
                Some("College"),
                Some("College"),
                Some("College"),
                Some("x"),
                Some("2 yr"),
            ]),
        ];
        rows_match_materialized(&build, &whole, 2);
    }

    /// A float key folds `-0.0` into `0.0` and every NaN into one, as the materialized join
    /// does, so the two agree on what matches.
    #[test]
    fn float_keys_stream_with_the_canonical_identity() {
        use arrow::array::Float64Array;
        let f = |v: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(v.to_vec())) };
        let build = vec![f(&[0.0, f64::NAN, 1.5]), i64s(&[1, 1, 1])];
        let whole = vec![f(&[-0.0, -f64::NAN, 1.5, 2.0]), i64s(&[1, 1, 1, 1])];
        rows_match_materialized(&build, &whole, 1);
    }

    /// A dictionary-encoded build side and a plain probe agree once both are decoded, and a
    /// probe whose key types differ from the build's is refused rather than compared.
    #[test]
    fn a_dictionary_build_streams_and_a_different_probe_type_is_refused() {
        use arrow::array::{DictionaryArray, LargeStringArray, StringArray};
        use arrow::datatypes::Int32Type;
        let dict: DictionaryArray<Int32Type> = vec!["a", "b", "a", "c"].into_iter().collect();
        let build = vec![Arc::new(dict) as ArrayRef, i64s(&[1, 2, 3, 4])];
        let whole = vec![
            Arc::new(StringArray::from(vec!["a", "c", "b", "a"])) as ArrayRef,
            i64s(&[1, 4, 9, 3]),
        ];
        rows_match_materialized(&build, &whole, 3);
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 4, 0.01, 1 << 16).expect("rows");
        let other = vec![
            Arc::new(LargeStringArray::from(vec!["a"])) as ArrayRef,
            i64s(&[1]),
        ];
        assert!(!probe.accepts(&other));
    }

    /// A three-column integer key streams too — the star-schema fact-to-fact shape
    /// (`store_sales ⋈ store_returns` on ticket/item/customer). Before [`I64xNKeys`] this
    /// returned `None`, so the caller materialized the whole probe relation.
    #[test]
    fn three_column_integer_keys_stream() {
        let build = vec![i64s(&[1, 1, 2]), i64s(&[7, 8, 7]), i64s(&[5, 5, 6])];
        let whole = vec![
            i64s(&[1, 2, 1, 1]),
            i64s(&[8, 7, 8, 7]),
            i64s(&[5, 6, 9, 5]),
        ];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 4, 0.01, 1 << 16).unwrap();
        let idx = probe.probe(&whole).unwrap();
        // (1,8,5)→build 1; (2,7,6)→build 2; (1,8,9) matches nothing; (1,7,5)→build 0.
        // The third probe row is what a prefix-only comparison would wrongly match.
        assert_eq!(
            idx.left.iter().collect::<Vec<_>>(),
            vec![Some(0), Some(1), Some(3)]
        );
        assert_eq!(
            idx.right.iter().collect::<Vec<_>>(),
            vec![Some(1), Some(2), Some(0)]
        );
    }

    /// Splitting a three-key probe into morsels emits exactly what one whole probe does.
    #[test]
    fn three_column_morsels_match_the_whole_relation() {
        let build = vec![i64s(&[1, 2, 3]), i64s(&[1, 2, 3]), i64s(&[1, 2, 3])];
        let whole = vec![
            i64s(&[3, 1, 9, 2, 1]),
            i64s(&[3, 1, 9, 2, 4]),
            i64s(&[3, 1, 9, 2, 1]),
        ];
        let morsels = [
            vec![i64s(&[3, 1]), i64s(&[3, 1]), i64s(&[3, 1])],
            vec![i64s(&[9, 2, 1]), i64s(&[9, 2, 4]), i64s(&[9, 2, 1])],
        ];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 5, 0.01, 1 << 16).unwrap();
        let all = probe.probe(&whole).unwrap();

        let mut left: Vec<Option<u32>> = Vec::new();
        let mut right: Vec<Option<u32>> = Vec::new();
        let mut base = 0u32;
        for morsel in &morsels {
            let part = probe.probe(morsel).unwrap();
            left.extend(part.left.iter().map(|l| l.map(|v| v + base)));
            right.extend(part.right.iter());
            base += morsel[0].len() as u32;
        }
        assert_eq!(left, all.left.iter().collect::<Vec<_>>());
        assert_eq!(right, all.right.iter().collect::<Vec<_>>());
    }

    /// `Right`/`Full` must see every morsel before emitting unmatched build rows, so they
    /// are refused and the caller keeps the materialized path.
    #[test]
    fn build_driven_join_types_are_refused() {
        let build = vec![i64s(&[1])];
        for jt in [JoinType::Right, JoinType::Full] {
            assert!(BroadcastProbe::new(&build, jt, 1, 0.01, 1 << 16).is_none());
        }
    }

    /// A build too large for one cache-resident table stays on the radix path.
    #[test]
    fn an_oversized_build_is_refused() {
        let big = vec![i64s(&vec![
            1i64;
            super::super::RADIX_MIN_BUILD_ROWS_BROADCAST + 1
        ])];
        assert!(BroadcastProbe::new(&big, JoinType::Inner, 1, 0.01, 1 << 16).is_none());
        let ok = vec![i64s(&vec![1i64; 1024])];
        assert!(BroadcastProbe::new(&ok, JoinType::Inner, 1, 0.01, 1 << 16).is_some());
    }

    /// What cannot be probed per morsel falls back rather than silently taking a different
    /// path: an empty key, and a join that must see every morsel before it can emit the build
    /// rows nothing matched. Key *width* is not a reason to refuse, nor a mix of types, nor a
    /// float: those encode as rows (`mixed_integer_and_string_keys_stream`).
    #[test]
    fn unsupported_key_shapes_are_refused() {
        use arrow::array::StringArray;
        let mixed: Vec<ArrayRef> = vec![i64s(&[1]), Arc::new(StringArray::from(vec!["a"]))];
        assert!(BroadcastProbe::new(&mixed, JoinType::Inner, 1, 0.01, 1 << 16).is_some());
        assert!(BroadcastProbe::new(&[], JoinType::Inner, 1, 0.01, 1 << 16).is_none());
        for join_type in [JoinType::Right, JoinType::Full] {
            assert!(BroadcastProbe::new(&mixed, join_type, 1, 0.01, 1 << 16).is_none());
        }
    }

    /// A single **byte** key streams, and morsel-by-morsel reproduces the whole relation
    /// exactly — the same invariant the integer path rests on, over the shape that used to
    /// fall through to the partitioned (shuffling) join.
    #[test]
    fn byte_keys_stream_and_match_the_whole_relation() {
        use arrow::array::StringArray;
        let strs = |v: &[&str]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
        let build = vec![strs(&["ab", "cd", "ef"])];
        let whole = vec![strs(&["ef", "ab", "zz", "cd", "ab"])];
        let morsels = [vec![strs(&["ef", "ab"])], vec![strs(&["zz", "cd", "ab"])]];

        let probe = BroadcastProbe::new(&build, JoinType::Inner, 5, 0.01, 1 << 16).unwrap();
        assert!(probe.accepts(&whole));
        let all = probe.probe(&whole).unwrap();
        assert_eq!(
            all.left.iter().collect::<Vec<_>>(),
            vec![Some(0), Some(1), Some(3), Some(4)]
        );
        assert_eq!(
            all.right.iter().collect::<Vec<_>>(),
            vec![Some(2), Some(0), Some(1), Some(0)]
        );

        let mut left: Vec<Option<u32>> = Vec::new();
        let mut right: Vec<Option<u32>> = Vec::new();
        let mut base = 0u32;
        for morsel in &morsels {
            let part = probe.probe(morsel).unwrap();
            left.extend(part.left.iter().map(|l| l.map(|v| v + base)));
            right.extend(part.right.iter());
            base += morsel[0].len() as u32;
        }
        assert_eq!(left, all.left.iter().collect::<Vec<_>>());
        assert_eq!(right, all.right.iter().collect::<Vec<_>>());
    }

    /// A null byte key matches nothing (`NULL = NULL` is unknown), including when the whole
    /// probe column is null — arrow's `Null` type carries no validity buffer, which is the
    /// shape that has produced a cartesian product here before.
    #[test]
    fn a_null_byte_key_matches_nothing() {
        use arrow::array::StringArray;
        let build: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![
            Some("ab"),
            None,
            Some("cd"),
        ]))];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 3, 0.01, 1 << 16).unwrap();
        let keys: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![None, Some("ab"), None]))];
        let idx = probe.probe(&keys).unwrap();
        assert_eq!(idx.left.iter().collect::<Vec<_>>(), vec![Some(1)]);
        assert_eq!(idx.right.iter().collect::<Vec<_>>(), vec![Some(0)]);
    }

    /// The byte type is part of the shape: a `Utf8` table must refuse a `Binary` morsel
    /// rather than compare the two as raw bytes.
    #[test]
    fn a_probe_of_a_different_byte_type_is_refused() {
        use arrow::array::{BinaryArray, StringArray};
        let build: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec!["ab"]))];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 1, 0.01, 1 << 16).unwrap();
        let binary: Vec<ArrayRef> = vec![Arc::new(BinaryArray::from(vec![&b"ab"[..]]))];
        assert!(!probe.accepts(&binary));
        assert!(probe.probe(&binary).is_none());
    }

    /// `streaming_supported` must agree with `BroadcastProbe::new` about every key shape — the
    /// two are asked the same question by the same caller, one before materializing the build
    /// side and one after, and a disagreement is how a shape silently loses its fast path.
    #[test]
    fn streaming_supported_agrees_with_the_probe_on_byte_keys() {
        use arrow::array::{BinaryArray, Float64Array, LargeStringArray, StringArray};
        let cases: Vec<Vec<ArrayRef>> = vec![
            vec![Arc::new(StringArray::from(vec!["a"]))],
            vec![Arc::new(LargeStringArray::from(vec!["a"]))],
            vec![Arc::new(BinaryArray::from(vec![&b"a"[..]]))],
            vec![i64s(&[1])],
            vec![Arc::new(Float64Array::from(vec![1.0]))],
            vec![i64s(&[1]), Arc::new(StringArray::from(vec!["a"]))],
        ];
        for keys in cases {
            let types: Vec<DataType> = keys.iter().map(|k| k.data_type().clone()).collect();
            let refs: Vec<&DataType> = types.iter().collect();
            let supported = streaming_supported(JoinType::Inner, &refs, 1);
            let built = BroadcastProbe::new(&keys, JoinType::Inner, 1, 0.01, 1 << 16).is_some();
            assert_eq!(supported, built, "disagreement on {types:?}");
            assert!(supported, "{types:?} should stream");
            // ...and both refuse a join that must see every morsel.
            assert!(!streaming_supported(JoinType::Full, &refs, 1));
            assert!(BroadcastProbe::new(&keys, JoinType::Full, 1, 0.01, 1 << 16).is_none());
        }
    }

    /// A probe presenting a different *number* of key columns than the table was built for
    /// is refused rather than compared on a prefix.
    #[test]
    fn a_probe_of_the_wrong_key_width_is_refused() {
        let build = vec![i64s(&[1]), i64s(&[2]), i64s(&[3])];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 1, 0.01, 1 << 16).unwrap();
        assert!(!probe.accepts(&[i64s(&[1]), i64s(&[2])]));
        assert!(probe
            .probe(&[i64s(&[1]), i64s(&[2]), i64s(&[3]), i64s(&[4])])
            .is_none());
    }

    /// An empty morsel probes to nothing without panicking (the tail of a relation whose
    /// row count is an exact multiple of the morsel size).
    #[test]
    fn an_empty_morsel_yields_no_pairs() {
        let build = vec![i64s(&[1, 2])];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 0, 0.01, 1 << 16).unwrap();
        let idx = probe.probe(&[i64s(&[])]).unwrap();
        assert_eq!(idx.left.len(), 0);
        assert_eq!(idx.right.len(), 0);
    }

    /// `accepts` gates the shape once so the per-morsel probe cannot fail.
    #[test]
    fn accepts_matches_the_built_shape() {
        let build = vec![i64s(&[1])];
        let probe = BroadcastProbe::new(&build, JoinType::Inner, 1, 0.01, 1 << 16).unwrap();
        assert!(probe.accepts(&[i64s(&[1, 2])]));
        assert!(!probe.accepts(&[i64s(&[1]), i64s(&[2])])); // wrong arity
        assert!(probe.probe(&[i64s(&[1]), i64s(&[2])]).is_none());
    }

    /// A `Left` join emits every probe row, matched or not — per morsel, as it must.
    #[test]
    fn left_join_emits_unmatched_probe_rows_per_morsel() {
        let build = vec![i64s(&[2])];
        let probe = BroadcastProbe::new(&build, JoinType::Left, 2, 0.01, 1 << 16).unwrap();
        let idx = probe.probe(&[i64s(&[1, 2])]).unwrap();
        assert_eq!(idx.left.iter().collect::<Vec<_>>(), vec![Some(0), Some(1)]);
        assert_eq!(idx.right.iter().collect::<Vec<_>>(), vec![None, Some(0)]);
    }
}
