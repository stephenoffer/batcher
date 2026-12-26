//! The high-cardinality parallel aggregate: partition first, aggregate once.
//!
//! The default parallel aggregate is `partial → combine → finalize`: hash each morsel into
//! its own group table, then merge the tables. That is the right shape when grouping
//! *reduces* — `GROUP BY l_returnflag` turns 16,384 rows into 3, and the merge is trivial.
//!
//! It is the wrong shape when it does not. `GROUP BY l_orderkey` over TPC-H `lineitem`
//! yields ~4 rows per group, so a 16,384-row morsel's partial has ~4,096 groups and the
//! merge inherits nearly the whole relation. `GROUP BY l_orderkey, l_linenumber` reduces
//! nothing at all: every partial row survives, the combine concatenates 60 M rows of keys
//! and states, hashes them, bins them, and gathers them again. Measured at sf10: the whole
//! per-morsel hash build (~60 M inserts) is thrown away, and `combine` costs ~35 ns per
//! *partial row* — 2.25 s for a group-by that DuckDB answers in 429 ms.
//!
//! When grouping does not reduce, the pre-aggregation is pure overhead. Partition the input
//! morsels by group key instead, and aggregate each partition exactly once. Equal keys
//! co-locate, so the partitions are key-disjoint and each one's partial is already final:
//! `combine` degenerates to `combine([p]) ≡ p` and the union of the partitions is the
//! answer. One hash build over the relation instead of two, one gather instead of three.
//!
//! This is not a second aggregation semantics — it is `partition → partial → finalize`,
//! the exact composition `bc_interp::dist` runs across machines, executed across cores.
//!
//! **Choosing between them is a runtime decision, not an estimate.** The optimizer's `ndv`
//! for a group key is a sketch, and after a filter it is a guess about a distribution
//! nobody has measured. So the executor measures: it partials a sample of morsels — work
//! the reducing path needs anyway — and reads the reduction those partials actually
//! achieved. Below [`REDUCTION_CEILING`] the sample says grouping reduces, and its partials
//! are handed straight back to the standard path, unwasted.
//!
//! Memory is the caller's call, not this module's. The partition path holds the gathered
//! relation where the reducing path can spill its partials through grace partitioning, so
//! `par` admits [`partition_footprint`] against the memory pool first and keeps the bounded
//! shape when the pool says no. Under pressure, bounded beats fast.

use arrow::array::RecordBatch;
use bc_expr::Expr;
use bc_ir::{AggregateItem, ProjectionItem};
use bc_runtime::agg;
use rayon::prelude::*;

use crate::error::InterpError;
use crate::ops::{self, AggJit};

mod shape;
pub(crate) use shape::*;

/// What the executor should do with the aggregate's input, having measured it.
pub(crate) enum AggPlan {
    /// Grouping does not reduce. Partition on these keys, `width` ways, and aggregate each
    /// partition once — *if* the caller can hold the partitioned relation in memory. It is
    /// the caller that owns admission, so it may still decline; [`partials`] then computes
    /// the usual path.
    Partition {
        keys: Vec<String>,
        width: usize,
        /// The sample's group-count estimate, carried so a caller that *declines* the
        /// partitioned shape can still size the reducing path's regroup from it.
        groups: usize,
    },
    /// Grouping reduces (or partitioning was declined outright). Every morsel's partial,
    /// for the caller's usual `combine → finalize`, and the group count the sample estimates
    /// the merge will produce — which is what sizes the regroup's width
    /// (`agg::combine_sized`). `0` when nothing was sampled, meaning "not measured".
    Partials {
        partials: Vec<agg::Partial>,
        groups: usize,
    },
}

/// Decide the aggregate's shape by measuring what its group-by actually reduces.
///
/// `may_partition` is the caller's veto — see [`partitionable`]. When it is `None` this is
/// exactly the per-morsel partial map the executor has always run, with no sampling.
pub(crate) fn decide(
    morsels: &[RecordBatch],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    may_partition: Option<&[String]>,
) -> Result<AggPlan, InterpError> {
    let Some(keys) = may_partition else {
        return Ok(AggPlan::Partials {
            partials: partials(morsels, group_keys, aggregates, jit)?,
            groups: 0,
        });
    };

    // Sample: partial the first `n` morsels and read the reduction they achieved.
    let threads = rayon::current_num_threads().max(1);
    let n = sample_size(threads, morsels.len());
    let sampled = partials(&morsels[..n], group_keys, aggregates, jit)?;
    let rows_in: usize = morsels[..n].iter().map(|b| b.num_rows()).sum();
    let total_rows: usize = morsels.iter().map(|b| b.num_rows()).sum();
    let (partials, groups) = match shape_from_sample(&sampled, aggregates, rows_in, total_rows) {
        Shape::Chunks(groups) => (
            chunked_partials(morsels, group_keys, aggregates, jit, threads)?,
            groups,
        ),
        Shape::Partition(width, groups) => {
            let keys = keys.to_vec();
            return Ok(AggPlan::Partition {
                keys,
                width,
                groups,
            });
        }
        // Reducing: the sample is the first slice of the work, so keep it and do the rest. The
        // sample's group estimate travels with them — the merge that follows cannot measure
        // its own output size, and this is the only place that has.
        Shape::Morsels(groups) => {
            let mut all = sampled;
            all.par_extend(partials(&morsels[n..], group_keys, aggregates, jit)?.into_par_iter());
            (all, groups)
        }
    };
    Ok(AggPlan::Partials { partials, groups })
}

/// One partial per **worker** rather than per morsel: concatenate each worker's share and
/// hash it once, into one table.
///
/// The reducing path builds a hash table per 16,384-row morsel, and the sample rejects it
/// when a morsel's partial keeps too many of its rows. That test is right about the morsel
/// and blind to the *relation*: a `GROUP BY` producing 10,000 groups fills a morsel's table
/// almost completely — 0.61 rows kept per input row, three times the ceiling — while
/// reducing 10 M rows to 10 thousand. So the aggregate was routed to the partition path,
/// which hashes and **gathers the entire relation** to avoid a merge that a worker-sized
/// table makes small: 96 workers x 10,000 groups is 960 k partial rows against the 6.1 M a
/// per-morsel partial hands the same merge, and against 10 M rows gathered.
///
/// Measured on the H2O `groupby` suite at its 1e7-row tier, this is the 10,000-group band
/// specifically, and it is where the suite loses: `sum(v1) BY id1, id2` ran at **2.86x**
/// DuckDB on two string keys and 2.02x on two integer ones, while the same query at 100
/// groups (0.92x) and at 100,000 (1.44x / 0.82x) sits either side of it.
///
/// The partials are the same partials — `eval_partial_jit` over a contiguous slice of the
/// same rows, in the same order — so `combine`, `finalize`, the spill path and the
/// distributed reduce are untouched. This is invariant #7's `partial` computed over a bigger
/// unit, and nothing else.
pub(crate) fn chunked_partials(
    morsels: &[RecordBatch],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    chunks: usize,
) -> Result<Vec<agg::Partial>, InterpError> {
    let per = morsels.len().div_ceil(chunks.max(1)).max(1);
    let schema = morsels[0].schema();
    morsels
        .par_chunks(per)
        .map(|chunk| {
            // One morsel is already contiguous; concatenating it would copy it for nothing.
            match chunk {
                [only] => ops::eval_partial_jit(only, group_keys, aggregates, jit),
                many => {
                    let joined = arrow::compute::concat_batches(&schema, many)
                        .map_err(crate::error::InterpError::from)?;
                    ops::eval_partial_jit(&joined, group_keys, aggregates, jit)
                }
            }
        })
        .collect()
}

/// One partial per morsel — the reducing path's first step, and the fallback when the
/// caller declines a [`AggPlan::Partition`] it cannot fit in memory.
pub(crate) fn partials(
    morsels: &[RecordBatch],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
) -> Result<Vec<agg::Partial>, InterpError> {
    morsels
        .par_iter()
        .map(|b| ops::eval_partial_jit(b, group_keys, aggregates, jit))
        .collect()
}

/// Runs of morsels (as indices) whose first key column's value ranges do not overlap.
///
/// This is the partition the relation already has, for free. `partitioned_aggregate` pays
/// [`ops::partition_morsels`] — a gather of every row of every column into hash buckets — to
/// obtain key-disjoint pieces. When the key arrives **ordered**, the pieces are already there:
/// morsel `i`'s largest key is below morsel `i + 1`'s smallest, so a cut between them separates
/// the key space exactly as a hash bucket does, and applying it copies nothing at all.
///
/// That is the shape of every `GROUP BY` on a clustered key — TPC-H's `l_orderkey`, a lakehouse
/// table's declared sort key, a time-ordered ingest — and it is where the gather hurts most,
/// because a key that barely reduces is precisely the one whose gather moves the whole relation.
/// Measured on 60M rows grouping to 15M on a sorted `Int64` key, `min`/`max` aggregates:
///
/// | phase | ms |
/// |---|---:|
/// | `partition_morsels` (the gather) | 150 |
/// | the aggregation itself | 70 |
///
/// **Separation is established, never assumed.** The bounds are read off the data with arrow's
/// `min`/`max`, so an input that merely *claims* an order — a lakehouse `sorted_by` nothing
/// enforces on write — cannot make this fire. Getting it wrong would not be slow, it would split
/// one group across two runs and emit it twice, which is why the test is on values rather than
/// on metadata.
///
/// Why the **first** key column alone decides: if run A's first-column maximum is strictly below
/// run B's first-column minimum, then no composite key can appear in both, whatever the later
/// columns hold. A tighter test would admit more inputs; this one is sufficient and needs one
/// column's bounds.
///
/// Declines a null-bearing key (`min`/`max` skip nulls, so a null key could sit in two runs and
/// become two groups) and anything but `Int64` — the analytical key shape after the FFI boundary
/// widens narrow integers, and the one whose ordering is unambiguous. Returns `None` when fewer
/// than [`MIN_DISJOINT_RUNS_PER_THREAD`] runs per worker can be cut, which is the low-cardinality
/// case: one group then spans many morsels, no cut is legal, and the existing paths are right.
pub(crate) fn key_disjoint_runs(
    morsels: &[RecordBatch],
    keys: &[String],
    workers: usize,
) -> Option<Vec<Vec<usize>>> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{DataType, Int64Type};

    let key = keys.first()?;
    if morsels.len() < 2 {
        return None;
    }
    // One morsel's key bounds, or `None` for a shape this cannot reason about.
    let bounds_of = |b: &RecordBatch| -> Option<(i64, i64)> {
        let col = b.column_by_name(key)?;
        if col.data_type() != &DataType::Int64 || col.null_count() > 0 || col.is_empty() {
            return None;
        }
        let a = col.as_primitive::<Int64Type>();
        Some((
            arrow::compute::kernels::aggregate::min(a)?,
            arrow::compute::kernels::aggregate::max(a)?,
        ))
    };

    // Aim for two runs per worker and accept one, so the overshoot below has somewhere to go.
    let total: usize = morsels.iter().map(|b| b.num_rows()).sum();
    let target = total
        .div_ceil(workers.max(1).saturating_mul(MIN_DISJOINT_RUNS_PER_THREAD))
        .max(1);

    // **Estimate the cut rate before scanning.** Reading every morsel's bounds costs a pass
    // over the key column — 6 ms on TPC-H sf10's 60M-row `l_orderkey` — and the answer is
    // usually no. A relation whose morsels arrive interleaved (ten parquet files read in
    // parallel, say) has a legal cut at well under 1% of its boundaries, where an ordered one
    // has a cut wherever a group happens not to straddle a morsel edge — for a key with a few
    // rows per group, most of them. Those two rates are orders of magnitude apart, so a sample
    // of boundaries separates them without touching the rest of the relation.
    //
    // Sampling is sound here because it only decides whether to *look*: the cut points the runs
    // are actually built from are read off the data in the scan below, never estimated.
    let boundaries = morsels.len() - 1;
    // Every morsel carries the relation's schema, so a key of a type this cannot bound (a
    // string, a date) declines here, before any sample is fanned out across the pool.
    if morsels[0].column_by_name(key)?.data_type() != &DataType::Int64 {
        return None;
    }
    // The samples are read in parallel. Each one is two morsels' bounds, a pass over 256 KiB of
    // key that is not in cache, and taken one after another they cost what the scan they gate
    // is meant to save: on sf1 `lineitem`'s unordered `l_suppkey`, 90 samples took **3.0 ms**
    // of a 12.7 ms `GROUP BY`, all of it before declining. The count is the same in any order,
    // and a sample with no bounds declines the whole relation either way.
    //
    // `min` then `max`, never `clamp`: with fewer morsels than the sample wants, `clamp`'s
    // bounds cross and it panics.
    let samples = workers.saturating_mul(2).max(8).min(boundaries).max(1);
    let cuts: Vec<bool> = (0..samples)
        .into_par_iter()
        .map(|s| {
            let i = s.saturating_mul(boundaries) / samples;
            Some(bounds_of(&morsels[i])?.1 < bounds_of(&morsels[i + 1])?.0)
        })
        .collect::<Option<_>>()?;
    let hits = cuts.iter().filter(|&&cut| cut).count();
    // Extrapolate to the whole relation and require comfortably more cuts than runs wanted —
    // a cut only helps where it falls near a target boundary, so parity would not be enough.
    if hits.saturating_mul(boundaries) < workers.saturating_mul(2).saturating_mul(samples) {
        return None;
    }

    let bounds: Vec<(i64, i64)> = morsels.par_iter().map(bounds_of).collect::<Option<_>>()?;

    // Cut in key order (a stable sort on the data, never on timing): TPC-H `lineitem`'s files are
    // `l_orderkey` ranges listed `.1`, `.10`, `.100`, ..., which arrival order left uncuttable.
    let mut order: Vec<usize> = (0..morsels.len()).collect();
    order.sort_by_key(|&i| bounds[i].0);

    // A cut must be legal against **everything that follows**, not the next morsel alone. This
    // was `hi < bounds[i + 1].0` with `hi` reset per cut, which asks the weaker question; the
    // two agree on an ordered relation and not on a **concatenation of two**, where the left
    // side cuts freely as its keys ascend and the right restarts at the bottom, leaving every
    // left run overlapping the run holding the right. `concat_disjoint` then emits each shared
    // key twice — a `GROUP BY` returning one key on two rows. `INTERSECT`/`EXCEPT` lower to
    // `union → GROUP BY k` and build exactly that: over 6M sorted rows against 1.5M,
    // `INTERSECT` returned 4,906 where the answer is 1,472,588. Prefix max against suffix min
    // is the fix, still one O(morsels) pass, and the prefix max is **not** reset at a cut —
    // the guarantee is about all earlier runs, not the current one.
    let mut suffix_min = vec![i64::MAX; morsels.len() + 1];
    for p in (0..morsels.len()).rev() {
        suffix_min[p] = suffix_min[p + 1].min(bounds[order[p]].0);
    }

    // Close a run at the first *legal* cut past its share of the rows.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let (mut start, mut rows, mut prefix_max) = (0usize, 0usize, i64::MIN);
    for p in 0..morsels.len() {
        let i = order[p];
        rows += morsels[i].num_rows();
        prefix_max = prefix_max.max(bounds[i].1);
        let cuttable = p + 1 < morsels.len() && prefix_max < suffix_min[p + 1];
        if cuttable && rows >= target {
            runs.push(order[start..=p].to_vec());
            (start, rows) = (p + 1, 0);
        }
    }
    runs.push(order[start..].to_vec());
    (runs.len() >= workers.max(1).max(2)).then_some(runs)
}

/// Runs *aimed for* per worker — the cut points are then accepted wherever the key allows one,
/// and the path is taken when at least one run per worker came out.
///
/// Aiming at one per worker and demanding one per worker cannot both be met: a run closes at the
/// first legal cut *past* its share of the rows, so it always overshoots slightly and the count
/// lands just under the worker count. Aiming at two and accepting one leaves that slack, and
/// gives rayon something to steal with when the cuts fall unevenly.
///
/// The one-per-worker floor is also what keeps this off the low-cardinality group-by: there a
/// group spans many morsels, almost no cut between them is legal, and the handful of runs that
/// come out would run the aggregate on a handful of cores.
const MIN_DISJOINT_RUNS_PER_THREAD: usize = 2;

/// Aggregate each key-disjoint run of morsels independently, and concatenate.
///
/// Each run holds every row for the keys inside it and no row for any other, so its partial is
/// already final — the identical argument [`partitioned_aggregate`] makes about its hash
/// buckets, reached without the gather. A run of one morsel is aggregated directly; a longer one
/// aggregates each morsel and merges with `combine`, which is cheap here because it is a merge
/// *within* a run (a few morsels' worth of groups, cache-resident) rather than across the whole
/// relation.
pub(crate) fn disjoint_run_aggregate(
    morsels: &[RecordBatch],
    runs: &[Vec<usize>],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    funcs: &[agg::AggFunc],
) -> Result<Vec<RecordBatch>, InterpError> {
    runs.par_iter()
        .map(|run| {
            let partial = match run.as_slice() {
                [] => return Ok(None),
                [only] => ops::eval_partial_jit(&morsels[*only], group_keys, aggregates, jit)?,
                many => {
                    let parts: Vec<agg::Partial> = many
                        .iter()
                        .map(|&i| ops::eval_partial_jit(&morsels[i], group_keys, aggregates, jit))
                        .collect::<Result<_, _>>()?;
                    agg::combine(&parts, funcs)?
                }
            };
            let agg_columns = agg::finalize(funcs, &partial)?;
            ops::build_agg_batch(group_keys, aggregates, &partial.group_columns, &agg_columns)
                .map(Some)
        })
        .filter_map(|r| r.transpose())
        .collect()
}

/// Peak bytes the partition path holds: the gathered, partitioned relation (~1× the input)
/// **plus** the source morsels it was gathered from, which stay live until the gather
/// completes — so the true working set is ~2× the input, not 1×. The caller admits this
/// against the memory pool before committing (and records it as the operator's peak), so a
/// 1× estimate systematically under-admitted the non-reducing group-by this path exists for
/// and could OOM where the reducing/spilling path would have stayed bounded.
pub(crate) fn partition_footprint(input_bytes: u64) -> usize {
    input_bytes.saturating_mul(2) as usize
}

/// The group keys to partition on, or `None` when this aggregate must keep the reducing path.
///
/// Declined when the keys are computed rather than plain columns (nothing to route on),
/// when there is a single morsel (partitioning one hash table costs and saves nothing), or
/// when there are no group keys (a global aggregate has one group by definition). Whether
/// the *memory* is there is a separate question, and the caller's: see [`partition_footprint`].
pub(crate) fn partitionable(
    group_keys: &[ProjectionItem],
    morsels: &[RecordBatch],
) -> Option<Vec<String>> {
    if group_keys.is_empty() || morsels.len() < 2 {
        return None;
    }
    plain_key_columns(group_keys)
}

/// The group keys as plain input-column names, or `None` if any key is computed.
///
/// Partitioning routes rows by the *values* of columns present in the morsel. A computed
/// key (`GROUP BY x + 1`, `GROUP BY date_trunc(...)`) has no such column, so that plan
/// keeps the reducing path rather than growing a second expression-evaluation site here.
pub(crate) fn plain_key_columns(group_keys: &[ProjectionItem]) -> Option<Vec<String>> {
    group_keys
        .iter()
        .map(|k| match &k.expr {
            Expr::Col { name } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// Aggregate `morsels` by partitioning on `keys`, then grouping each partition once.
///
/// Each partition holds every row for the keys that hashed to it and no row for any other,
/// so its partial is final: `finalize` applies directly and the partitions' output batches
/// concatenate to the whole result. Group order is unspecified for a hash aggregate — the
/// standard path's order already depends on the worker count — so callers compare these as
/// multisets, exactly as they do today.
pub(crate) fn partitioned_aggregate(
    morsels: &[RecordBatch],
    keys: &[String],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    funcs: &[agg::AggFunc],
    partitions: usize,
) -> Result<Vec<RecordBatch>, InterpError> {
    partitioned_partials(morsels, keys, group_keys, aggregates, jit, partitions)?
        .par_iter()
        .map(|partial| {
            let agg_columns = agg::finalize(funcs, partial)?;
            ops::build_agg_batch(group_keys, aggregates, &partial.group_columns, &agg_columns)
        })
        .collect()
}

/// Partition `morsels` on `keys` and group each partition once, returning one partial per
/// non-empty partition.
///
/// The partitions are **key-disjoint**: a row's bucket is a function of its key value alone,
/// so every row of a group lands in the same one and each partial is already final. That is
/// what lets [`partitioned_aggregate`] finalize each independently, and what lets a caller
/// that needs them as *one* partial glue them with `agg::concat_disjoint` — a concat — rather
/// than `agg::combine`, which would re-hash the whole relation to rediscover that no key is
/// shared.
pub(crate) fn partitioned_partials(
    morsels: &[RecordBatch],
    keys: &[String],
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    partitions: usize,
) -> Result<Vec<agg::Partial>, InterpError> {
    let t0 = std::time::Instant::now();
    let buckets = ops::partition_morsels(morsels, keys, partitions)?;
    let split = t0.elapsed();
    let t1 = std::time::Instant::now();
    let out: Result<Vec<agg::Partial>, InterpError> = buckets
        .par_iter()
        .filter(|b| b.num_rows() > 0)
        .map(|bucket| ops::eval_partial_jit(bucket, group_keys, aggregates, jit))
        .collect();
    if std::env::var("BATCHER_DEBUG_AGGSPLIT").is_ok() {
        eprintln!(
            "AGGSPLIT split={:?} aggregate={:?} parts={}",
            split,
            t1.elapsed(),
            partitions
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A morsel of `rows` consecutive keys starting at `from`, each repeated `per` times.
    fn keyed(from: i64, rows: usize, per: i64) -> RecordBatch {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};
        use std::sync::Arc;
        let k: Vec<i64> = (0..rows as i64).map(|i| from + i / per).collect();
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(k))]).expect("batch")
    }

    /// **A concatenation of two ordered relations is not an ordered relation**, and cutting it
    /// as though it were is how a `GROUP BY` returns the same key twice.
    ///
    /// This is the shape `INTERSECT`/`EXCEPT` produce — they lower to `union → GROUP BY k`, so
    /// the aggregate sees one side's morsels ascending and then the other side's ascending
    /// again from the bottom. Cutting on "is this run below the *next* morsel?" cuts freely
    /// through the first side and then cannot cut again, leaving every one of those runs
    /// overlapping the run that holds the second side. Over 6M rows against 1.5M that made
    /// `INTERSECT` return 4,906 rows where the answer is 1,472,588.
    ///
    /// The property asserted is the one `concat_disjoint` is promised, checked on the cut
    /// points rather than inferred: no key may appear in two runs.
    #[test]
    fn two_ordered_relations_concatenated_are_never_cut_into_overlapping_runs() {
        use arrow::array::AsArray;
        use arrow::datatypes::Int64Type;

        let per = 4i64;
        // Each "side" is ordered on its own; together they restart the key space once.
        let side: Vec<RecordBatch> = (0..200)
            .map(|m| keyed(m as i64 * 1_000 / per, 1_000, per))
            .collect();
        let morsels: Vec<RecordBatch> = side.iter().chain(side.iter()).cloned().collect();
        let keys = vec!["k".to_string()];

        let Some(runs) = key_disjoint_runs(&morsels, &keys, 8) else {
            return; // declining is a correct answer for this shape
        };
        let mut seen: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        for (r, run) in runs.iter().enumerate() {
            for &m in run {
                for &k in morsels[m].column(0).as_primitive::<Int64Type>().values() {
                    if let Some(&prev) = seen.get(&k) {
                        assert_eq!(prev, r, "key {k} appears in runs {prev} and {r}");
                    } else {
                        seen.insert(k, r);
                    }
                }
            }
        }
    }

    /// The runs this cuts must be **key-disjoint**, because that is the entire licence for
    /// finalizing each one on its own: a key appearing in two runs is emitted as two groups,
    /// silently. So the property is checked directly on the cut points rather than inferred
    /// from the ordering they were derived from.
    #[test]
    fn every_cut_separates_the_key_space() {
        use arrow::array::AsArray;
        use arrow::datatypes::Int64Type;
        // 400 morsels of 1,000 rows, four rows per key: most morsel edges fall inside a group,
        // so the cuts have to be *found* rather than taken at every boundary.
        let per = 4i64;
        let morsels: Vec<RecordBatch> = (0..400)
            .map(|m| keyed(m as i64 * 1_000 / per, 1_000, per))
            .collect();
        let keys = vec!["k".to_string()];
        let runs = key_disjoint_runs(&morsels, &keys, 8).expect("an ordered key yields runs");
        assert!(
            runs.len() >= 8,
            "wanted at least one run per worker, got {}",
            runs.len()
        );
        // The runs tile the morsels exactly, and no key spans two of them.
        let mut tiled: Vec<usize> = runs.iter().flatten().copied().collect();
        tiled.sort_unstable();
        assert_eq!(tiled, (0..morsels.len()).collect::<Vec<_>>());
        let mut last_max: Option<i64> = None;
        for run in &runs {
            let (mut lo, mut hi) = (i64::MAX, i64::MIN);
            for b in run.iter().map(|&i| &morsels[i]) {
                let a = b.column(0).as_primitive::<Int64Type>();
                for i in 0..a.len() {
                    lo = lo.min(a.value(i));
                    hi = hi.max(a.value(i));
                }
            }
            if let Some(prev) = last_max {
                assert!(
                    prev < lo,
                    "run starting at {lo} overlaps the previous run ending at {prev}"
                );
            }
            last_max = Some(hi);
        }
    }

    /// Ordered pieces arriving out of order -- TPC-H `lineitem`'s files listed `.1`, `.10`,
    /// `.100`, `.11`, ... -- still cut, because the cuts are made in key order. Each run must
    /// still be disjoint from every other, which is checked on the values, and the runs must
    /// cover every morsel exactly once.
    #[test]
    fn ordered_pieces_out_of_order_still_cut_into_disjoint_runs() {
        use arrow::array::AsArray;
        use arrow::datatypes::Int64Type;
        let per = 3i64;
        // Eight pieces of fifty morsels, each piece an ascending key range of its own.
        let piece = |p: usize| -> Vec<RecordBatch> {
            (0..50)
                .map(|m| keyed(((p * 50 + m) as i64) * 1_000 / per, 1_000, per))
                .collect()
        };
        let morsels: Vec<RecordBatch> = [0usize, 7, 3, 1, 6, 2, 5, 4]
            .iter()
            .flat_map(|&p| piece(p))
            .collect();
        let keys = vec!["k".to_string()];
        let runs = key_disjoint_runs(&morsels, &keys, 8).expect("ordered pieces yield runs");
        assert!(runs.len() >= 8, "got {} runs", runs.len());
        let mut tiled: Vec<usize> = runs.iter().flatten().copied().collect();
        tiled.sort_unstable();
        assert_eq!(tiled, (0..morsels.len()).collect::<Vec<_>>());
        let mut owner: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        for (r, run) in runs.iter().enumerate() {
            for &m in run {
                for &k in morsels[m].column(0).as_primitive::<Int64Type>().values() {
                    assert_eq!(*owner.entry(k).or_insert(r), r, "key {k} in two runs");
                }
            }
        }
    }

    /// A key whose morsels interleave has no legal cut, and must be refused rather than cut
    /// somewhere that splits a group. This is the shape of a relation read from several files
    /// in parallel, which is what TPC-H's `lineitem` arrives as.
    #[test]
    fn an_interleaved_key_yields_no_runs() {
        // Every morsel spans the whole key range, so no boundary separates anything.
        let morsels: Vec<RecordBatch> = (0..400).map(|_| keyed(0, 1_000, 1)).collect();
        assert!(key_disjoint_runs(&morsels, &["k".to_string()], 8).is_none());
    }

    /// A null in the key is refused: `min`/`max` skip nulls, so a null-keyed row could sit in
    /// two runs and be emitted as two groups.
    #[test]
    fn a_null_key_is_refused() {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};
        use std::sync::Arc;
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let morsels: Vec<RecordBatch> = (0..400)
            .map(|m| {
                let k: Vec<Option<i64>> = (0..1_000i64)
                    .map(|i| {
                        if i == 7 {
                            None
                        } else {
                            Some(m as i64 * 1_000 + i)
                        }
                    })
                    .collect();
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(k))])
                    .expect("batch")
            })
            .collect();
        assert!(key_disjoint_runs(&morsels, &["k".to_string()], 8).is_none());
    }

    /// A key of a type this cannot bound is refused even when its morsels arrive in order.
    #[test]
    fn a_string_key_is_refused() {
        use arrow::array::StringArray;
        use arrow::datatypes::{DataType, Field, Schema};
        use std::sync::Arc;
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Utf8, false)]));
        let morsels: Vec<RecordBatch> = (0..400)
            .map(|m| {
                let k: Vec<String> = (0..1_000).map(|i| format!("{m:04}{i:04}")).collect();
                RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(k))])
                    .expect("batch")
            })
            .collect();
        assert!(key_disjoint_runs(&morsels, &["k".to_string()], 8).is_none());
    }

    /// Rows a morsel of `m` rows draws from a domain of `d` distinct keys yields, per the
    /// coupon-collector curve [`estimated_groups`] inverts. The oracle for the tests below.
    fn distinct_in(rows: f64, domain: f64) -> f64 {
        domain * (1.0 - (-rows / domain).exp())
    }

    /// A **clustered** key is the one shape the coupon-collector inversion cannot read, and
    /// getting it wrong is what routes a 15M-group aggregate to the merge-heavy path. Four
    /// rows per key laid out in key order: every morsel holds 1,024 distinct keys out of 4,096
    /// rows, exactly as a 1,050-value domain would — and the morsels share no key, which a
    /// small domain never does.
    #[test]
    fn a_clustered_key_is_not_read_as_a_tiny_domain() {
        let (morsels, per_morsel_rows, per_morsel_groups) = (61usize, 4096usize, 1024usize);
        let rows = morsels * per_morsel_rows;
        let summed = morsels * per_morsel_groups;
        let total = 59_986_052usize;
        // The bare inversion: four orders of magnitude low, and the reason this test exists.
        assert!(
            estimated_groups(rows, summed, morsels, total) < 2_000,
            "the unaided inversion is expected to under-read a clustered key"
        );
        // Disjoint morsels (union == sum) say the domain cannot be that small.
        let spread = estimated_groups_spread(rows, summed, summed, morsels, total);
        assert!(
            (14_000_000..=16_000_000).contains(&spread),
            "a clustered key must read as ~15M groups, got {spread}"
        );
    }

    /// …and a genuinely small domain must still read as small. Every morsel holds nearly the
    /// whole domain, so the sample's union is far below the sum of its morsels' counts and the
    /// correction stays out of the way.
    #[test]
    fn a_small_domain_is_still_read_as_small() {
        let (morsels, per_morsel_rows, domain) = (61usize, 4096usize, 1000usize);
        let rows = morsels * per_morsel_rows;
        let summed = morsels * domain; // every morsel sees all of it
        let spread = estimated_groups_spread(rows, summed, domain, morsels, 59_986_052);
        assert!(
            spread < 2_000,
            "a 1,000-value domain must not be inflated by the spread correction, got {spread}"
        );
        assert_eq!(spread, estimated_groups(rows, summed, morsels, 59_986_052));
    }

    /// A **skewed** key defeats both readings at once, and the union is what rescues it.
    ///
    /// Hot values put most of every morsel's keys in every other morsel's, so the disjointness
    /// test fails and the linear read is not taken; the long tail makes each morsel's own ratio
    /// look like a domain of ten thousand. ClickBench `GROUP BY URL` is this shape: 275,494
    /// groups in 1 M rows, read as ~10 k. The union of the sample's own partials is 30,000
    /// keys that were *counted*, so no estimate below it can be right.
    #[test]
    fn a_skewed_key_is_floored_at_the_keys_the_sample_actually_held() {
        let (morsels, per_morsel_rows) = (4usize, 16_384usize);
        let rows = morsels * per_morsel_rows;
        let summed = 36_000usize; // ~9,000 distinct per morsel
        let union = 30_000usize; // heavy overlap: 0.83 of the sum, under SPREAD_MIN
        let total = 1_000_000usize;
        assert!(
            (union as f64) / (summed as f64) < SPREAD_MIN,
            "the fixture must be on the branch the linear read does not reach"
        );
        let base = estimated_groups(rows, summed, morsels, total);
        assert!(
            base < union,
            "the unaided inversion is expected to fall below the counted union, got {base}"
        );
        assert_eq!(
            estimated_groups_spread(rows, summed, union, morsels, total),
            union,
            "an estimate below a measured lower bound is wrong however the curve reads"
        );
    }

    /// The floor is a *lower* bound and never becomes the answer on its own: where the model
    /// already reads higher than the union, the model wins.
    #[test]
    fn the_union_floor_does_not_lower_a_larger_estimate() {
        let (morsels, per_morsel_rows, per_morsel_groups) = (61usize, 4096usize, 1024usize);
        let rows = morsels * per_morsel_rows;
        let summed = morsels * per_morsel_groups;
        let total = 59_986_052usize;
        let spread = estimated_groups_spread(rows, summed, summed, morsels, total);
        assert!(
            spread > summed,
            "the clustered read is far above its own union and must stay there, got {spread}"
        );
    }

    /// The correction only ever raises the estimate, and never past one group per row — both
    /// properties the decisions downstream rely on.
    #[test]
    fn the_spread_correction_only_raises_and_stays_bounded() {
        let total = 1_000_000usize;
        for union in [1usize, 10, 1_000, 40_000, 60_000] {
            let summed = 61 * 1_000;
            let rows = 61 * 4_096;
            let base = estimated_groups(rows, summed, 61, total);
            let spread = estimated_groups_spread(rows, summed, union, 61, total);
            assert!(
                spread >= base,
                "the correction must never lower the estimate"
            );
            assert!(spread <= total, "never more groups than rows");
        }
    }

    /// The estimator must recover the group count a uniform key really produces, because
    /// that count is what sizes the partitioning. Checked against the closed form at four
    /// cardinalities spanning "grouping barely reduces" to "every row is its own group".
    #[test]
    fn group_estimate_tracks_the_real_group_count() {
        let morsel = 16_384.0;
        let total = 8_000_000.0;
        for domain in [100_000.0, 1_000_000.0, 4_000_000.0, 16_000_000.0] {
            let sample_morsels = 16;
            let sample_rows = morsel * sample_morsels as f64;
            let sample_groups = distinct_in(morsel, domain) * sample_morsels as f64;
            let est = estimated_groups(
                sample_rows as usize,
                sample_groups as usize,
                sample_morsels,
                total as usize,
            ) as f64;
            let actual = distinct_in(total, domain);
            let err = (est - actual).abs() / actual;
            assert!(
                err < 0.05,
                "domain={domain}: estimated {est}, actual {actual}"
            );
        }
    }

    /// The estimate is a width input, so it must stay inside the bounds that hold for *any*
    /// key distribution — never fewer groups than the sample already saw, never more than
    /// one per row — however adversarial the sample is.
    #[test]
    fn group_estimate_stays_within_its_provable_bounds() {
        for (rows, groups, morsels, total) in [
            (16_384, 16_384, 1, 8_000_000), // every sampled row distinct
            (16_384, 1, 1, 8_000_000),      // one group
            (16_384, 8_000, 1, 16_384),     // the sample is the whole relation
            (0, 0, 0, 8_000_000),           // nothing sampled
            (1, 1, 1, 1),                   // a one-row relation
        ] {
            let est = estimated_groups(rows, groups, morsels, total);
            assert!(est <= total, "{est} groups over {total} rows");
            if rows > 0 && groups > 0 {
                // The floor is the *average* per-morsel count, not the sum: see the note in
                // `estimated_groups` on why the sum is not a lower bound.
                let seen_by_one_morsel = (groups / morsels).min(total);
                assert!(
                    est >= seen_by_one_morsel,
                    "{est} below the {seen_by_one_morsel} seen"
                );
            }
        }
    }

    /// The width must fill the pool at any cardinality and never run away: one partition per
    /// core is the floor even for a handful of groups, and the ceiling holds however many
    /// groups are estimated.
    #[test]
    fn radix_width_is_bounded_by_cores_and_the_ceiling() {
        for threads in [1usize, 4, 16, 96] {
            assert!(radix_width(1, threads) >= threads, "below one per core");
            assert!(
                radix_width(usize::MAX, threads) <= MAX_PARTITIONS,
                "past the ceiling"
            );
            for groups in [1usize, 10_000, 1_000_000, 100_000_000] {
                let w = radix_width(groups, threads);
                // Every worker takes the same number of buckets, so the split has no
                // straggler round — the property that replaced "round to a power of two".
                assert!(
                    w.is_multiple_of(threads) || w == MAX_PARTITIONS,
                    "width {w} is not a multiple of {threads} workers"
                );
                assert!((threads..=MAX_PARTITIONS).contains(&w) || w >= threads);
            }
        }
    }

    /// The property the width exists for: a partition's share of the groups stays bounded as
    /// the aggregate grows, until the ceiling binds. That is what keeps each partition's hash
    /// table cache-resident instead of scaling with the relation.
    #[test]
    fn width_bounds_the_groups_per_partition() {
        let ceiling = MAX_PARTITIONS * GROUPS_PER_PARTITION;
        for groups in [100_000usize, 1_000_000, 4_000_000, ceiling] {
            let w = radix_width(groups, 16);
            assert!(
                groups / w <= GROUPS_PER_PARTITION,
                "{groups} groups over {w} partitions exceeds the target"
            );
        }
    }

    /// The sample must stay a small fraction of the input, because the partition path
    /// discards it. One morsel per core made a 306-morsel (5 M-row) aggregate sample 96
    /// morsels — a third of the data.
    #[test]
    fn sample_is_a_bounded_fraction_of_the_input() {
        assert_eq!(sample_size(96, 306), 19); // 6% of the morsels, not 31%
        assert_eq!(sample_size(96, 1600), 96); // capped by cores, never above them
        assert_eq!(sample_size(96, 64), 4); // small input: the floor, not 64
        assert_eq!(sample_size(96, 2), 2); // fewer morsels than the floor
        assert_eq!(sample_size(1, 306), 1); // single core
        assert!((1..=306).contains(&sample_size(8, 306)));
    }

    /// Never sample more morsels than exist, nor zero of them.
    /// `shape_from_sample` skips the sample merge when the saturating estimate alone rules
    /// chunking out, which is sound only because the spread estimate it would have computed is
    /// never below the saturating one.
    #[test]
    fn the_spread_estimate_never_reads_below_the_saturating_one() {
        for total in [100_000usize, 6_000_000, 60_000_000] {
            for morsels in [1usize, 4, 22] {
                let rows = morsels * 16_384;
                for per in [1usize, 100, 5_000, 12_000, 16_384] {
                    let per_morsel = per * morsels;
                    for union in [1, per, per_morsel / 2 + 1, per_morsel] {
                        let low = estimated_groups(rows, per_morsel, morsels, total);
                        let spread =
                            estimated_groups_spread(rows, per_morsel, union, morsels, total);
                        assert!(
                            spread >= low,
                            "{total} {morsels} {per} {union}: {spread} < {low}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sample_size_is_in_range() {
        for threads in [1usize, 2, 8, 96] {
            for morsels in [1usize, 2, 3, 10, 100, 306, 10_000] {
                let n = sample_size(threads, morsels);
                assert!(
                    n >= 1 && n <= morsels,
                    "threads={threads} morsels={morsels} n={n}"
                );
                assert!(n <= threads.max(1), "sample exceeds cores");
            }
        }
    }
    use arrow::array::{ArrayRef, Int64Array};
    use bc_ir::AggFunc;
    use std::sync::Arc;

    fn morsel(keys: &[i64], vals: &[i64]) -> RecordBatch {
        RecordBatch::try_from_iter(vec![
            ("k", Arc::new(Int64Array::from(keys.to_vec())) as ArrayRef),
            ("v", Arc::new(Int64Array::from(vals.to_vec())) as ArrayRef),
        ])
        .unwrap()
    }

    fn group_keys() -> Vec<ProjectionItem> {
        vec![ProjectionItem {
            expr: Expr::Col { name: "k".into() },
            alias: "k".into(),
        }]
    }

    fn aggregates() -> Vec<AggregateItem> {
        vec![AggregateItem {
            func: AggFunc::Sum,
            input: Some(Expr::Col { name: "v".into() }),
            input2: None,
            order_by: Vec::new(),
            alias: "s".into(),
            param: None,
            interpolation: None,
        }]
    }

    /// Collect `(key, sum)` pairs from output batches, sorted — hash-group order is
    /// unspecified, so every assertion here compares multisets.
    fn pairs(batches: &[RecordBatch]) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        for b in batches {
            let k = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let s = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                out.push((k.value(i), s.value(i)));
            }
        }
        out.sort();
        out
    }

    fn run(morsels: &[RecordBatch], partitions: usize) -> Vec<RecordBatch> {
        let (gk, aggs) = (group_keys(), aggregates());
        let jit = ops::compile_agg(&gk, &aggs, &morsels[0]);
        let funcs = ops::agg_funcs(&aggs);
        partitioned_aggregate(morsels, &["k".into()], &gk, &aggs, &jit, &funcs, partitions).unwrap()
    }

    /// The invariant: partitioning then aggregating equals aggregating the whole relation.
    /// A key split across morsels must still land in exactly one partition and sum once.
    #[test]
    fn partitioned_aggregate_matches_the_whole_relation() {
        let morsels = [
            morsel(&[1, 2, 3, 1], &[10, 20, 30, 1]),
            morsel(&[2, 3, 1], &[2, 3, 100]),
            morsel(&[4], &[7]),
        ];
        assert_eq!(
            pairs(&run(&morsels, 8)),
            vec![(1, 111), (2, 22), (3, 33), (4, 7)]
        );
    }

    /// The partition count is a scheduling choice, never a semantic one.
    #[test]
    fn the_result_is_independent_of_the_partition_count() {
        let morsels = [
            morsel(&[1, 2, 1, 3], &[1, 2, 3, 4]),
            morsel(&[2, 1], &[5, 6]),
        ];
        let expect = vec![(1, 10), (2, 7), (3, 4)];
        for p in [1, 2, 3, 7, 16, 64] {
            assert_eq!(pairs(&run(&morsels, p)), expect, "partitions={p}");
        }
    }

    /// An all-distinct key is the case this path exists for: no reduction, every row a group.
    #[test]
    fn an_all_distinct_key_yields_one_group_per_row() {
        let morsels = [morsel(&[1, 2, 3], &[1, 1, 1]), morsel(&[4, 5], &[1, 1])];
        assert_eq!(
            pairs(&run(&morsels, 4)),
            vec![(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]
        );
    }

    /// A single group is the opposite extreme, and must still be correct if it gets here.
    #[test]
    fn a_single_group_collapses_to_one_row() {
        let morsels = [morsel(&[7, 7], &[1, 2]), morsel(&[7], &[3])];
        assert_eq!(pairs(&run(&morsels, 8)), vec![(7, 6)]);
    }

    fn plan(morsels: &[RecordBatch], may_partition: bool) -> AggPlan {
        let (gk, aggs) = (group_keys(), aggregates());
        let jit = ops::compile_agg(&gk, &aggs, &morsels[0]);
        let keys = vec!["k".to_string()];
        decide(
            morsels,
            &gk,
            &aggs,
            &jit,
            may_partition.then_some(keys.as_slice()),
        )
        .unwrap()
    }

    /// A reducing group-by keeps the partial/combine path — and every morsel is partialled
    /// exactly once, the sampled ones included. Ten rows to a group is well under
    /// `REDUCTION_CEILING`; a two-row group would sit above it and rightly partition.
    #[test]
    fn a_reducing_group_by_keeps_the_partial_path_and_wastes_no_sample() {
        let ones = [1i64; 10];
        let morsels = [morsel(&ones, &ones), morsel(&ones, &ones)];
        match plan(&morsels, true) {
            AggPlan::Partials { partials, .. } => assert_eq!(partials.len(), morsels.len()),
            AggPlan::Partition { .. } => panic!("4 rows into 1 group must read as reducing"),
        }
    }

    /// An all-distinct key is routed to the partition path.
    #[test]
    fn an_all_distinct_group_by_partitions() {
        let morsels = [morsel(&[1, 2], &[1, 1]), morsel(&[3, 4], &[1, 1])];
        match plan(&morsels, true) {
            AggPlan::Partition { keys, .. } => assert_eq!(keys, vec!["k".to_string()]),
            AggPlan::Partials { .. } => panic!("an all-distinct key does not reduce"),
        }
    }

    /// The caller's veto is absolute: no partitioning, whatever the measurement says.
    #[test]
    fn a_vetoed_aggregate_never_partitions() {
        let morsels = [morsel(&[1, 2], &[1, 1]), morsel(&[3, 4], &[1, 1])];
        assert!(matches!(plan(&morsels, false), AggPlan::Partials { .. }));
    }

    /// Both paths must agree — that is the whole contract. Same input, same answer.
    #[test]
    fn the_two_paths_agree_on_the_same_input() {
        let morsels = [
            morsel(&[1, 2, 3, 1], &[10, 20, 30, 1]),
            morsel(&[2, 3, 1], &[2, 3, 100]),
        ];
        let (gk, aggs) = (group_keys(), aggregates());
        let funcs = ops::agg_funcs(&aggs);

        let AggPlan::Partials { partials: ps, .. } = plan(&morsels, false) else {
            unreachable!()
        };
        let merged = agg::combine(&ps, &funcs).unwrap();
        let cols = agg::finalize(&funcs, &merged).unwrap();
        let combined = ops::build_agg_batch(&gk, &aggs, &merged.group_columns, &cols).unwrap();

        assert_eq!(
            pairs(std::slice::from_ref(&combined)),
            pairs(&run(&morsels, 8))
        );
    }

    /// A global aggregate and a lone morsel have nothing to partition.
    #[test]
    fn partitionable_declines_the_shapes_it_must() {
        let one = [morsel(&[1, 2], &[1, 1])];
        let two = [morsel(&[1], &[1]), morsel(&[2], &[1])];
        assert_eq!(partitionable(&group_keys(), &two), Some(vec!["k".into()]));
        assert_eq!(partitionable(&[], &two), None, "global aggregate");
        assert_eq!(partitionable(&group_keys(), &one), None, "single morsel");
    }

    /// A computed key has no column to route on, so the partition path must decline it.
    #[test]
    fn a_computed_group_key_is_not_partitionable() {
        assert_eq!(
            plain_key_columns(&group_keys()),
            Some(vec!["k".to_string()])
        );
        let computed = vec![ProjectionItem {
            expr: Expr::Binary {
                op: bc_expr::BinaryOp::Add,
                left: Box::new(Expr::Col { name: "k".into() }),
                right: Box::new(Expr::Lit {
                    value: bc_expr::Literal::Int(1),
                }),
            },
            alias: "k1".into(),
        }];
        assert_eq!(plain_key_columns(&computed), None);
    }
}
