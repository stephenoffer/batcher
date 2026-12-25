//! Distributed-execution primitives.
//!
//! These are the building blocks the (Python) distributed orchestrator composes
//! across Ray workers. They are exactly the mergeable pieces proven in
//! `bc-runtime`, surfaced at a granularity the orchestrator can map over
//! partitions:
//!
//! * [`partial_aggregate`] — a map task runs this on its partition, emitting
//!   *partial state* (group keys + per-aggregate state columns) as one batch.
//! * [`partition_batches`] — hash-shuffle a batch into one bucket per reducer.
//! * [`combine_finalize`] — a reduce task merges the partial states routed to it
//!   and finalizes them into output rows.
//!
//! `combine_finalize(partition(partial(pₖ)))` over all partitions equals a
//! single-node aggregation — the same property the `bc-runtime` tests assert,
//! now spanning machines.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow::datatypes::{Field, Schema};
use arrow::error::ArrowError;
use arrow::ipc::reader::StreamReader;
use bc_ir::{AggregateItem, ProjectionItem};
use bc_runtime::agg::spill::{
    combine_finalize_spilling as rt_combine_finalize_spilling, DiskSpillStore, SpillCodec,
    SpillStore,
};
use bc_runtime::{agg, shuffle};
use rayon::prelude::*;

use crate::error::InterpError;
use crate::ops;

/// Map step: aggregate one partition into partial state.
///
/// The output batch is `[group_key_columns..., state_columns...]`; state column
/// names are synthetic (`__s{agg}_{col}`) and decoded by [`combine_finalize`]
/// using the aggregate list (only `mean` has two state columns).
///
/// Parallel across the morsels of the input (rayon): a distributed map worker folds
/// tens of millions of rows here, and a single-threaded partial would pin it to one
/// core while the read (now ~16-way concurrent) finishes in a fraction of the time —
/// leaving the fold the whole bottleneck. Partial-aggregate per morsel and `combine`
/// (the same mergeable path the parallel executor uses): the combine of per-morsel
/// partials equals one partial over the whole input, so the result is bit-identical to
/// the sequential fold — only the core count changes. A single morsel stays sequential.
///
/// Which fold it runs is measured, not assumed, exactly as the single-node executor measures
/// it (`agg_par`): a sample of morsels says whether the group-by reduces. When it does not,
/// `combine` would re-hash nearly the whole partition to discover that almost every key is
/// unique, so the mapper hash-partitions its own partition instead and the merge becomes a
/// concat of key-disjoint partials. Both folds emit the same one partial-state batch and both
/// are `combine`d again by the reducer, so this changes only how much work the mapper does.
pub fn partial_aggregate(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    batches: &[RecordBatch],
) -> Result<RecordBatch, InterpError> {
    // The input is already morsel-sized (the map prefix's output), so partial-aggregate
    // each batch in parallel and `combine` — no `materialize` concat (it would serialize
    // the whole partition through one core, defeating the point). One batch stays
    // sequential. Runs on a dedicated pool sized to the worker's cores: Ray actors can
    // leave the *global* rayon pool sized to 1 (it is built before the cgroup affinity
    // lands), so `par_iter` on it would run single-threaded — the explicit pool is what
    // actually spreads the fold across all cores.
    let non_empty: Vec<&RecordBatch> = batches.iter().filter(|b| b.num_rows() > 0).collect();
    if non_empty.is_empty() {
        let combined = ops::materialize(batches).map_err(|_| InterpError::EmptyAggregateInput)?;
        let partial = ops::eval_partial(&combined, group_keys, aggregates)?;
        return partial_to_batch(group_keys, aggregates, &partial);
    }
    if non_empty.len() == 1 {
        let partial = ops::eval_partial(non_empty[0], group_keys, aggregates)?;
        return partial_to_batch(group_keys, aggregates, &partial);
    }
    let funcs = ops::agg_funcs(aggregates);
    let agg_jit = ops::compile_agg(group_keys, aggregates, non_empty[0]);
    // Share the executor's width-sized pool (NOT rayon's global pool, which a Ray worker
    // leaves at 1 thread — see `par::execute_parallel_with_metrics`), so the fold spreads
    // across every core. `usable_cores` reads the actor's applied CPU affinity *and* the
    // cgroup CPU quota, which is what a Ray/K8s worker is actually limited by.
    let width = bc_arrow::usable_cores();
    let owned: Vec<RecordBatch> = non_empty.iter().map(|b| (*b).clone()).collect();
    crate::par::pool_for(width)?.install(|| -> Result<RecordBatch, InterpError> {
        let sample_n = crate::agg_par::sample_size(width, owned.len());
        let sample: Vec<agg::Partial> = owned[..sample_n]
            .par_iter()
            .map(|b| ops::eval_partial_jit(b, group_keys, aggregates, &agg_jit))
            .collect::<Result<_, InterpError>>()?;
        let sample_rows: usize = owned[..sample_n].iter().map(|b| b.num_rows()).sum();
        let total_rows: usize = owned.iter().map(|b| b.num_rows()).sum();

        // The mapper faces the same choice the single-node executor does, for the same
        // reason: when the group-by does not reduce, `combine`ing the per-morsel partials
        // re-hashes nearly the whole partition to discover that almost every key is unique.
        // Partitioning the partition instead makes each bucket's partial final, so the merge
        // is a concat. Nothing about the wire format changes — the mapper still emits one
        // partial-state batch — and the reducer still combines across mappers, so this is a
        // local scheduling choice, not a second semantics.
        let width_of = match crate::agg_par::plain_key_columns(group_keys) {
            Some(keys) if owned.len() >= 2 => {
                crate::agg_par::width_from_sample(&sample, sample_rows, sample_n, total_rows)
                    .map(|w| (keys, w))
            }
            _ => None,
        };
        let merged = if let Some((keys, parts)) = width_of {
            let disjoint = crate::agg_par::partitioned_partials(
                &owned, &keys, group_keys, aggregates, &agg_jit, parts,
            )?;
            // Key-disjoint by construction (see `partitioned_partials`), so the merge is
            // a concat rather than a regroup.
            agg::concat_disjoint(&disjoint)?
        } else {
            let mut partials = sample;
            partials.par_extend(
                owned[sample_n..]
                    .par_iter()
                    .map(|b| ops::eval_partial_jit(b, group_keys, aggregates, &agg_jit))
                    .collect::<Result<Vec<_>, InterpError>>()?
                    .into_par_iter(),
            );
            agg::combine(&partials, &funcs)?
        };
        partial_to_batch(group_keys, aggregates, &merged)
    })
}

/// Per-aggregate partial-state column count (mean keeps sum+count; var/stddev keep
/// count+mean+M2; everything else a single accumulator).
fn agg_widths(aggregates: &[AggregateItem]) -> Vec<usize> {
    // Reuse the runtime's `state_arity` (the single source of truth) rather than a
    // duplicate table here — so a new multi-column aggregate (e.g. arg_min/arg_max)
    // works in the distributed path automatically.
    ops::agg_funcs(aggregates)
        .iter()
        .map(|f| f.state_arity())
        .collect()
}

/// Serialize a `Partial` into the wire batch `partial_aggregate` emits:
/// `[group_key_columns..., state_columns...]` with synthetic state names.
///
/// **An integer `SUM`'s state always leaves in its 128-bit form.** In-process it stays a bare
/// `Int64` while its total fits and goes 128-bit only on overflow (`bc_runtime::agg::int_sum`),
/// so two partials of one query can differ in type. That is harmless to `combine`, which
/// unifies them, and fatal to anything that pools the batches this returns under one schema
/// -- a shuffle file, a checkpoint that writes a spilled and a resident state as one IPC
/// file. So the batch that crosses the process boundary is widened, once per group.
pub(crate) fn partial_to_batch(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    partial: &agg::Partial,
) -> Result<RecordBatch, InterpError> {
    let widened = agg::widen_int_sum_states(partial, &ops::agg_funcs(aggregates))?;
    let partial = widened.as_ref().unwrap_or(partial);
    // Exact wire width: one column per group key plus every aggregate's state columns.
    let ncols = group_keys.len() + partial.states.iter().map(|s| s.len()).sum::<usize>();
    let mut fields = Vec::with_capacity(ncols);
    let mut columns = Vec::with_capacity(ncols);
    for (k, c) in group_keys.iter().zip(&partial.group_columns) {
        fields.push(Field::new(&k.alias, c.data_type().clone(), true));
        columns.push(c.clone());
    }
    for (a, state) in partial.states.iter().enumerate() {
        for (c, col) in state.iter().enumerate() {
            fields.push(Field::new(
                format!("__s{a}_{c}"),
                col.data_type().clone(),
                true,
            ));
            columns.push(col.clone());
        }
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// Decode partial-state batches back into `Partial`s, splitting the synthetic
/// state columns by each aggregate's width.
///
/// The batches arrive from other Ray workers, so their column count is validated
/// against the wire format (`n_keys + Σ widths`) before any column is indexed: a
/// version-skewed or corrupt partial yields a typed [`InterpError::MalformedPartial`]
/// the orchestrator can treat as a failed task (recompute) rather than panicking the
/// reducer on an out-of-bounds access.
fn batches_to_partials(
    n_keys: usize,
    widths: &[usize],
    partial_batches: &[RecordBatch],
) -> Result<Vec<agg::Partial>, InterpError> {
    let state: usize = widths.iter().sum();
    let expected = n_keys + state;
    let mut partials = Vec::with_capacity(partial_batches.len());
    for batch in partial_batches {
        if batch.num_columns() != expected {
            return Err(InterpError::MalformedPartial {
                expected,
                n_keys,
                state,
                got: batch.num_columns(),
            });
        }
        let group_columns: Vec<ArrayRef> = (0..n_keys).map(|i| batch.column(i).clone()).collect();
        let mut states = Vec::with_capacity(widths.len());
        let mut off = n_keys;
        for &w in widths {
            states.push((0..w).map(|c| batch.column(off + c).clone()).collect());
            off += w;
        }
        partials.push(agg::Partial {
            group_columns,
            states,
        });
    }
    Ok(partials)
}

/// Combine step (no finalize): merge partial-state batches into a single partial
/// batch in the *same* wire format. This lets a streaming/incremental driver keep
/// one running state, bounded by the number of groups, instead of accumulating
/// every micro-batch's partials before a final `combine_finalize`.
pub fn combine(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    partial_batches: &[RecordBatch],
) -> Result<RecordBatch, InterpError> {
    let widths = agg_widths(aggregates);
    let partials = batches_to_partials(group_keys.len(), &widths, partial_batches)?;
    if partials.is_empty() {
        return Err(InterpError::EmptyAggregateInput);
    }
    let funcs = ops::agg_funcs(aggregates);
    let merged = in_worker_pool(|| agg::combine(&partials, &funcs))??;
    partial_to_batch(group_keys, aggregates, &merged)
}

/// Folds partial-state batches as they arrive, merging when enough have gathered to pay for it.
///
/// Every [`combine`] re-hashes the running state, so merging on each arrival costs
/// `arrivals x groups`: a reducer fed by a hundred mappers with disjoint keys re-hashed what
/// it already held a hundred times. Waiting until the unmerged batches are as large as the
/// running state makes each merge at least double it, so the total work is a small multiple
/// of the input however many mappers there are.
///
/// The unmerged batches are bounded: they never exceed the running state, a floor below which
/// a merge is not worth starting, or a ceiling that holds however large the state grows.
/// `combine` is associative and commutative, so when the merges happen does not change the
/// answer (floating-point sums keep the reassociation bound every arrival order already has).
pub struct IncrementalCombine<'a> {
    group_keys: &'a [ProjectionItem],
    aggregates: &'a [AggregateItem],
    running: Option<RecordBatch>,
    pending: Vec<RecordBatch>,
    pending_bytes: usize,
    merges: usize,
}

impl<'a> IncrementalCombine<'a> {
    /// Unmerged bytes always allowed, so small arrivals are merged together.
    const FLOOR_BYTES: usize = 16 << 20;
    /// Unmerged bytes never exceeded, whatever the running state's size.
    const CEILING_BYTES: usize = 256 << 20;

    /// A fold holding nothing yet.
    #[must_use]
    pub fn new(group_keys: &'a [ProjectionItem], aggregates: &'a [AggregateItem]) -> Self {
        Self {
            group_keys,
            aggregates,
            running: None,
            pending: Vec::new(),
            pending_bytes: 0,
            merges: 0,
        }
    }

    /// Take in one arrival's partial-state batches, merging if enough are waiting.
    pub fn push(&mut self, batches: Vec<RecordBatch>) -> Result<(), InterpError> {
        self.pending_bytes += batches
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum::<usize>();
        self.pending.extend(batches);
        let running = self
            .running
            .as_ref()
            .map_or(0, RecordBatch::get_array_memory_size);
        if self.pending_bytes >= running.clamp(Self::FLOOR_BYTES, Self::CEILING_BYTES) {
            self.merge()?;
        }
        Ok(())
    }

    fn merge(&mut self) -> Result<(), InterpError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let mut parts = std::mem::take(&mut self.pending);
        self.pending_bytes = 0;
        parts.extend(self.running.take());
        self.running = Some(combine(self.group_keys, self.aggregates, &parts)?);
        self.merges += 1;
        Ok(())
    }

    /// The merged partial state, or `None` if nothing arrived.
    pub fn finish(mut self) -> Result<Option<RecordBatch>, InterpError> {
        self.merge()?;
        Ok(self.running)
    }

    /// The merged state finalized into output rows, or `None` if nothing arrived.
    ///
    /// Finalizing merges whatever is still waiting, so this costs one pass over the state
    /// where [`Self::finish`] followed by [`combine_finalize`] costs two.
    pub fn finish_finalized(mut self) -> Result<Option<RecordBatch>, InterpError> {
        self.pending.extend(self.running.take());
        if self.pending.is_empty() {
            return Ok(None);
        }
        combine_finalize(self.group_keys, self.aggregates, &self.pending).map(Some)
    }
}

/// Reduce step: merge the partial-state batches routed to one reducer and
/// finalize them into the output schema (group aliases + aggregate aliases).
pub fn combine_finalize(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    partial_batches: &[RecordBatch],
) -> Result<RecordBatch, InterpError> {
    let widths = agg_widths(aggregates);
    let partials = batches_to_partials(group_keys.len(), &widths, partial_batches)?;
    if partials.is_empty() {
        return Err(InterpError::EmptyAggregateInput);
    }

    let funcs = ops::agg_funcs(aggregates);
    let merged = in_worker_pool(|| agg::combine(&partials, &funcs))??;
    let agg_cols = agg::finalize(&funcs, &merged)?;
    ops::build_agg_batch(group_keys, aggregates, &merged.group_columns, &agg_cols)
}

/// Spilling reduce step: the out-of-core sibling of [`combine_finalize`].
///
/// A reducer must merge every partial routed to its key slice and finalize the result. When
/// that slice's group cardinality is large — a high-cardinality `GROUP BY`, a `DISTINCT`, a
/// `COUNT(DISTINCT)` — the merged state can exceed one worker's RAM, and the in-memory
/// [`combine_finalize`] OOMs. This reads the reducer's partials from their on-disk shuffle
/// files **one at a time**, grace-partitions them to disk by the group key, and merges one
/// hash partition at a time, so the reducer's peak memory is bounded to a single file plus a
/// single partition — independent of how large this reducer's slice of the dataset is. It is
/// the distributed arm of the single-node spilling aggregate: it reuses the *same* recursive
/// [`bc_runtime::agg::spill::combine_finalize_spilling`], so the result is identical to
/// [`combine_finalize`] over the same partials (group order differs — these are unordered
/// relations) and to the single-node aggregate. That is the mergeable-algebra invariant,
/// now holding out-of-core across machines.
///
/// `input_paths` are the Arrow-IPC *stream* files the shuffle wrote (one per mapper for this
/// reducer). `budget_bytes` is the reducer's memory envelope; `spill_dir` is scratch for the
/// grace partitions; `spill_compression` selects the IPC codec (see
/// [`SpillCodec::from_config_str`]). Reading the files here — rather than handing the reducer
/// a fully-materialized batch list — is what makes the bound hold end to end.
pub fn combine_finalize_spilling(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    input_paths: &[PathBuf],
    budget_bytes: usize,
    spill_dir: &Path,
    spill_compression: Option<&str>,
) -> Result<RecordBatch, InterpError> {
    let widths = agg_widths(aggregates);
    let funcs = ops::agg_funcs(aggregates);
    let n_keys = group_keys.len();

    let partitions = reduce_grace_partitions(input_paths, budget_bytes);
    let codec = SpillCodec::from_config_str(spill_compression);
    let dir = spill_dir.join(format!("reduce-{partitions}p"));
    let mut store = DiskSpillStore::with_codec(dir, partitions, codec)?;

    // A lazy, one-file-at-a-time stream of partials. The spill phase of
    // `combine_finalize_spilling` routes each partial to a hash partition and drops it, so
    // only one shuffle file's partials are ever resident. The iterator cannot yield a
    // `Result`, so a read/decode error is stashed and surfaced *after* the fold — a stashed
    // error stops the iterator early, the spiller finalizes whatever it routed, and we
    // discard that partial result and return the error.
    let mut read_err: Option<InterpError> = None;
    let res = {
        let iter = PartialFiles {
            paths: input_paths.iter(),
            buf: Vec::new().into_iter(),
            n_keys,
            widths: &widths,
            err: &mut read_err,
        };
        rt_combine_finalize_spilling(iter, &funcs, &mut store, budget_bytes)?
    };
    if let Some(e) = read_err {
        return Err(e);
    }
    // Touch the store's measured spill volume so a future metrics side-channel can read it;
    // for now it only anchors `store`'s lifetime past the fold. Correctness never depends on it.
    let _spilled = store.spilled_bytes();
    if res.group_columns.is_empty() && res.agg_columns.is_empty() {
        // The reducer's whole slice was empty (it received only empty keyed shards). Report a
        // zero-row result — the reducer's own schema is discarded downstream (the driver
        // supplies the result schema), and this matches the in-memory reduce's zero-row output
        // for the same input. A 0-column batch needs an explicit row count in Arrow.
        return Ok(RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(0)),
        )?);
    }
    ops::build_agg_batch(group_keys, aggregates, &res.group_columns, &res.agg_columns)
}

/// Initial grace fan-out for the reducer, estimated from the partials' *on-disk* bytes
/// (cheap — a `stat` per file, no read). On-disk bytes are a floor for the in-memory state
/// (IPC never expands), so an under-estimate is safe: `combine_finalize_spilling` re-partitions
/// any partition still over budget once it sees the true in-memory size. At least 2 (spilling
/// with 1 partition saves no memory); capped so a pathological ratio cannot open a huge fan-out.
fn reduce_grace_partitions(paths: &[PathBuf], budget_bytes: usize) -> usize {
    let total: u64 = paths
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum();
    let budget = budget_bytes.max(1) as u64;
    crate::spill_split::grace_bucket_count(total as usize, budget as usize)
}

/// The Arrow IPC end-of-stream marker: a continuation token followed by a zero length.
const IPC_EOS: [u8; 8] = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0];

/// Fail unless `file` ends with the IPC end-of-stream marker, leaving it rewound to the start.
///
/// The stream reader treats a bare end of file as the end of the stream, so a staging file
/// cut exactly between two batches decodes cleanly and its tail is simply gone: a short
/// bucket, and a reduce that returns fewer groups with no error. Every gather file is
/// written by a writer that finishes the stream (`write_gather_file`), so a missing marker
/// can only mean the file was truncated after it was written.
fn ensure_stream_finished(file: &mut std::fs::File, path: &Path) -> Result<(), InterpError> {
    use std::io::{Read, Seek, SeekFrom};
    let len = file.metadata().map_err(ArrowError::from)?.len();
    let mut tail = [0u8; 8];
    let finished = len >= tail.len() as u64
        && file.seek(SeekFrom::End(-8)).is_ok()
        && file.read_exact(&mut tail).is_ok()
        && tail == IPC_EOS;
    file.seek(SeekFrom::Start(0)).map_err(ArrowError::from)?;
    if finished {
        Ok(())
    } else {
        Err(InterpError::from(ArrowError::IpcError(format!(
            "shuffle staging file {} has no end-of-stream marker: it was truncated after it \
             was written, and reading it would silently drop its last batches",
            path.display()
        ))))
    }
}

/// Read one Arrow-IPC stream file (a shuffle bucket for this reducer) into its partials.
/// Bounded by a single file — the reducer never holds more than one at a time.
fn read_partials_file(
    path: &Path,
    n_keys: usize,
    widths: &[usize],
) -> Result<Vec<agg::Partial>, InterpError> {
    let mut file = std::fs::File::open(path).map_err(ArrowError::from)?;
    ensure_stream_finished(&mut file, path)?;
    let reader = StreamReader::try_new(std::io::BufReader::new(file), None)?;
    let batches = reader.collect::<Result<Vec<RecordBatch>, ArrowError>>()?;
    let partials = batches_to_partials(n_keys, widths, &batches)?;
    // Drop *keyed* zero-row partials (empty shuffle shards): they carry no groups and no
    // state, so routing them is a no-op — but if a reducer receives *only* such shards, the
    // spiller must see no partials at all and return the empty result, rather than routing
    // zero rows into every partition and then `concat`-ing an empty set of arrays (which
    // errors). A *global* (n_keys == 0) partial always carries one state row (COUNT over
    // nothing is 0), so it is never dropped.
    Ok(partials
        .into_iter()
        .filter(|p| n_keys == 0 || p.group_columns.first().is_some_and(|c| !c.is_empty()))
        .collect())
}

/// A lazy iterator over the partials in a list of shuffle files, opened one file at a time.
/// Yields `Partial`s for `combine_finalize_spilling` to route+drop; a read error is recorded
/// in `err` and ends iteration (see [`combine_finalize_spilling`]).
struct PartialFiles<'a> {
    paths: std::slice::Iter<'a, PathBuf>,
    buf: std::vec::IntoIter<agg::Partial>,
    n_keys: usize,
    widths: &'a [usize],
    err: &'a mut Option<InterpError>,
}

impl Iterator for PartialFiles<'_> {
    type Item = agg::Partial;

    fn next(&mut self) -> Option<agg::Partial> {
        loop {
            if let Some(p) = self.buf.next() {
                return Some(p);
            }
            if self.err.is_some() {
                return None;
            }
            let path = self.paths.next()?;
            match read_partials_file(path, self.n_keys, self.widths) {
                Ok(v) => self.buf = v.into_iter(),
                Err(e) => {
                    *self.err = Some(e);
                    return None;
                }
            }
        }
    }
}

/// Run a rayon-parallel data-plane step inside the worker's **width-sized** pool rather
/// than rayon's global pool. A Ray map/reduce actor leaves the global pool sized to one
/// thread — it is built before the actor's cgroup CPU affinity lands — so the
/// rayon-parallel kernels in `bc_runtime` (the high-cardinality combine's regroup/merge,
/// the shuffle's hash + scatter) would pin a worker that processes millions of rows to a
/// single core. The width-sized pool (the same fix `partial_aggregate` applies to the map
/// fold) spreads them across every core the actor owns. Result-identical; scheduling only.
fn in_worker_pool<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T, InterpError> {
    let width = bc_arrow::usable_cores();
    Ok(crate::par::pool_for(width)?.install(f))
}

/// Hash-shuffle `batches` into `num_partitions` buckets by the given key columns.
/// Returns one (single-batch) relation per bucket — the unit a reducer consumes.
///
/// Buckets straight from the mapper's morsels, gathering each row **once**
/// (`ops::partition_morsels_by_index`). Concatenating first (`materialize`) and then
/// `partition_by_keys`-ing the result gathers every row a second time — two full copies
/// of the mapper's entire output, on every shuffle of every distributed query. The
/// buckets, their contents, and the row order within each are identical either way (a
/// row's bucket is a deterministic function of its key, and the gather visits morsels
/// and rows in order), which is what the single-node shuffle join already relies on.
pub fn partition_batches(
    batches: &[RecordBatch],
    key_indices: &[usize],
    num_partitions: usize,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    partition_batches_salted(batches, key_indices, num_partitions, 0)
}

/// [`partition_batches`] with an independent re-mix of the key hash.
///
/// `salt == 0` is exactly [`partition_batches`], which is the cluster-wide bucket
/// assignment and must not be perturbed. A non-zero salt is for the *local* decision of how
/// to re-split a bucket that did not fit in memory, where the unsalted hash is not merely a
/// poor choice but an inert one: bucket assignment reads the low bits at a power-of-two
/// count, so re-partitioning a 16-way bucket into 8 sub-buckets sends every row to
/// `bucket & 7` — one sub-bucket, always, at every level of the recursion.
///
/// Equal keys still co-locate, because the salt is a function of the recursion depth and
/// never of the row. That is what keeps each sub-bucket an independent instance of the same
/// reduce whose union is the same relation.
pub fn partition_batches_salted(
    batches: &[RecordBatch],
    key_indices: &[usize],
    num_partitions: usize,
    salt: u64,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    let parts = in_worker_pool(|| {
        ops::partition_morsels_by_index_salted(batches, key_indices, num_partitions, salt)
    })??;
    Ok(parts.into_iter().map(|b| vec![b]).collect())
}

/// Range-shuffle `batches` into `n_buckets` globally-ordered buckets by the leading
/// sort key at `key_index` and the ascending `boundaries` — the distributed-sort
/// counterpart of the hash [`partition_batches`]. Bucket order is the sort order, so a
/// reducer sorts its bucket and the driver concatenates buckets (reversed when
/// `descending`) with no merge. Returns one (single-batch) relation per bucket.
pub fn range_partition_batches(
    batches: &[RecordBatch],
    key_index: usize,
    boundaries: &[f64],
    n_buckets: usize,
    nulls_first: bool,
    descending: bool,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    let combined = ops::materialize(batches)?;
    let parts = in_worker_pool(|| {
        shuffle::range_partition_by_key(
            &combined,
            key_index,
            boundaries,
            n_buckets,
            nulls_first,
            descending,
        )
    })??;
    Ok(parts.into_iter().map(|b| vec![b]).collect())
}

/// As [`range_partition_batches`], but for a **byte-lexicographic** leading key — `Utf8`,
/// `LargeUtf8`, `Binary`, `LargeBinary` or `FixedSizeBinary` — compared by its bytes, which is
/// the ordering arrow's sort gives all five, so the per-range sorts concatenate into the same
/// relation a single global sort produces.
///
/// The numeric path compares as `f64` and would read `"12"` as `12.0`, disagreeing with that
/// lexical order, which is why a byte key needs its own routing rather than a cast.
pub fn range_partition_batches_bytes(
    batches: &[RecordBatch],
    key_index: usize,
    boundaries: &[impl AsRef<[u8]> + Sync],
    n_buckets: usize,
    nulls_first: bool,
    descending: bool,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    let combined = ops::materialize(batches)?;
    let key = combined.column(key_index).clone();
    let parts = in_worker_pool(|| {
        shuffle::range_partition_by_byte_key(
            &combined,
            &key,
            boundaries,
            n_buckets,
            nulls_first,
            descending,
        )
    })??;
    Ok(parts.into_iter().map(|b| vec![b]).collect())
}

/// [`range_partition_batches_bytes`] for the `Utf8`/`LargeUtf8` spelling, whose boundaries
/// cross the FFI as `String`. A `String` *is* its bytes, so this is a signature and not a
/// second routing.
pub fn range_partition_batches_str(
    batches: &[RecordBatch],
    key_index: usize,
    boundaries: &[String],
    n_buckets: usize,
    nulls_first: bool,
    descending: bool,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    range_partition_batches_bytes(
        batches,
        key_index,
        boundaries,
        n_buckets,
        nulls_first,
        descending,
    )
}

/// Sample a byte-lexicographic sort key's distribution as ascending values at `probs`, the
/// counterpart of the KLL quantile grid the numeric distributed sort samples with.
/// Returns an empty grid when the column is absent, empty, or entirely null.
pub fn byte_key_quantiles(
    batches: &[RecordBatch],
    key_name: &str,
    probs: &[f64],
) -> Result<Vec<Vec<u8>>, InterpError> {
    let combined = ops::materialize(batches)?;
    match combined.column_by_name(key_name) {
        None => Ok(Vec::new()),
        Some(col) => Ok(shuffle::byte_quantiles(col, probs)?),
    }
}

/// [`byte_key_quantiles`] rendered as text, for a `Utf8`/`LargeUtf8` key whose boundaries
/// cross the FFI as `str`.
pub fn string_key_quantiles(
    batches: &[RecordBatch],
    key_name: &str,
    probs: &[f64],
) -> Result<Vec<String>, InterpError> {
    let combined = ops::materialize(batches)?;
    match combined.column_by_name(key_name) {
        None => Ok(Vec::new()),
        Some(col) => Ok(shuffle::string_quantiles(col, probs)?),
    }
}

/// Skew-aware shuffle for a single-key distributed join: like [`partition_batches`],
/// but a *hot* key's rows are salted across reducers instead of overloading one.
/// `replicate=false` (probe side) fans each hot row to one salted bucket;
/// `replicate=true` (build side) replicates each hot row to all salted buckets, so
/// every salted probe bucket can match it. Cold keys hash exactly as the unsalted
/// shuffle, so the joined relation is unchanged — only the hot key's work moves off
/// a single reducer. See [`shuffle::salted_partition_by_keys`].
pub fn salted_partition_batches(
    batches: &[RecordBatch],
    key_indices: &[usize],
    num_partitions: usize,
    hot_keys: &std::collections::HashSet<String>,
    salt_count: u32,
    replicate: bool,
) -> Result<Vec<Vec<RecordBatch>>, InterpError> {
    let combined = ops::materialize(batches)?;
    let parts = in_worker_pool(|| {
        shuffle::salted_partition_by_keys(
            &combined,
            key_indices,
            num_partitions,
            hot_keys,
            salt_count,
            replicate,
        )
    })??;
    Ok(parts.into_iter().map(|b| vec![b]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::DataType;

    /// One input chunk as `(key column, value column)`, nulls included. The partition
    /// tests build relations chunk by chunk to prove that how a relation happens to be
    /// morselized never changes which reducer a key lands on.
    type FloatChunk = (Vec<Option<f64>>, Vec<Option<f64>>);
    type IntChunk = (Vec<Option<i64>>, Vec<Option<i64>>);

    fn batch(n_cols: usize) -> RecordBatch {
        let fields: Vec<Field> = (0..n_cols)
            .map(|i| Field::new(format!("c{i}"), DataType::Int64, true))
            .collect();
        let cols: Vec<ArrayRef> = (0..n_cols)
            .map(|_| Arc::new(Int64Array::from(vec![1i64])) as ArrayRef)
            .collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap()
    }

    /// `n` disjoint integer groups starting at `start`, as one mapper's partial for `sum`.
    fn sum_partial(
        keys: &[ProjectionItem],
        aggs: &[AggregateItem],
        start: i64,
        n: i64,
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let k: ArrayRef = Arc::new(Int64Array::from_iter_values(start..start + n));
        let input = RecordBatch::try_new(schema, vec![k.clone(), k]).unwrap();
        partial_aggregate(keys, aggs, &[input]).unwrap()
    }

    /// Folding arrivals incrementally gives the one-shot answer, in far fewer merges than
    /// arrivals. Sixty-four mappers with disjoint keys is the shape that re-hashed the whole
    /// running state on every arrival.
    #[test]
    fn incremental_combine_matches_one_shot_and_merges_rarely() {
        let (keys, aggs) = (gk("k"), vec![agg(AggFunc::Sum, Some("v"), None, None, "s")]);
        let arrivals: Vec<_> = (0..64)
            .map(|m| sum_partial(&keys, &aggs, m * 40_000, 40_000))
            .collect();
        let rows = |b: &RecordBatch| -> BTreeMap<i64, i64> {
            let col = |i: usize| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
            col(0)
                .values()
                .iter()
                .copied()
                .zip(col(1).values().iter().copied())
                .collect()
        };
        let want = rows(&combine_finalize(&keys, &aggs, &arrivals).unwrap());
        assert_eq!(want.len(), 64 * 40_000);

        let mut fold = IncrementalCombine::new(&keys, &aggs);
        for a in &arrivals {
            fold.push(vec![a.clone()]).unwrap();
        }
        assert!(
            fold.merges > 0,
            "the fixture never reached the merge threshold"
        );
        assert!(fold.merges <= 8, "{} merges for 64 arrivals", fold.merges);
        let got = fold.finish_finalized().unwrap().unwrap();
        assert!(rows(&got) == want);

        // The un-finalized form is still a partial another reducer can merge.
        let mut fold = IncrementalCombine::new(&keys, &aggs);
        for a in &arrivals {
            fold.push(vec![a.clone()]).unwrap();
        }
        let partial = fold.finish().unwrap().unwrap();
        assert!(rows(&combine_finalize(&keys, &aggs, &[partial]).unwrap()) == want);
    }

    /// Nothing arriving is `None`, not an error: every bucket of a reducer can be empty.
    #[test]
    fn incremental_combine_of_nothing_is_none() {
        let (keys, aggs) = (gk("k"), vec![agg(AggFunc::Sum, Some("v"), None, None, "s")]);
        let fold = || IncrementalCombine::new(&keys, &aggs);
        assert!(fold().finish().unwrap().is_none());
        assert!(fold().finish_finalized().unwrap().is_none());
        let mut one = fold();
        one.push(Vec::new()).unwrap();
        assert!(one.finish().unwrap().is_none());
    }

    /// A version-skewed/corrupt partial (wrong column count) from another worker is
    /// rejected with a typed error before any column is indexed — never an
    /// out-of-bounds panic on the reducer.
    #[test]
    fn malformed_partial_is_typed_error_not_panic() {
        // Expect n_keys (1) + widths (2 + 1 = 3) = 4 columns; give 2.
        match batches_to_partials(1, &[2, 1], &[batch(2)]) {
            Err(InterpError::MalformedPartial {
                expected,
                n_keys,
                state,
                got,
            }) => assert_eq!((expected, n_keys, state, got), (4, 1, 3, 2)),
            _ => panic!("expected Err(MalformedPartial)"),
        }
    }

    /// A correctly-shaped batch decodes into one partial with the right arity split.
    #[test]
    fn well_formed_partial_decodes() {
        let partials = batches_to_partials(1, &[2, 1], &[batch(4)]).unwrap();
        assert_eq!(partials.len(), 1);
        assert_eq!(partials[0].group_columns.len(), 1);
        let widths: Vec<usize> = partials[0].states.iter().map(|s| s.len()).collect();
        assert_eq!(widths, vec![2, 1]);
    }

    // ----------------------------------------------------------------------------------
    // Full mergeable-invariant composition tests: the distributed map/shuffle/reduce
    // pipeline (`partial_aggregate` -> `partition_batches` -> `combine_finalize`) over N
    // partitions MUST equal the single-node aggregate, for every aggregate and every edge
    // key (-0.0/0.0, NaN, NULL, dup keys spanning morsels/partitions). Composed directly,
    // no Ray.
    // ----------------------------------------------------------------------------------
    use arrow::array::{BooleanArray, Float64Array};
    use bc_ir::{AggFunc, AggregateItem, ProjectionItem};
    use std::collections::BTreeMap;

    fn col(name: &str) -> bc_expr::Expr {
        bc_expr::Expr::Col { name: name.into() }
    }

    fn gk(name: &str) -> Vec<ProjectionItem> {
        vec![ProjectionItem {
            expr: col(name),
            alias: name.into(),
        }]
    }

    /// One aggregate item over `input` (and optional `input2` ordering key / second input).
    fn agg(
        func: AggFunc,
        input: Option<&str>,
        input2: Option<&str>,
        param: Option<f64>,
        alias: &str,
    ) -> AggregateItem {
        AggregateItem {
            func,
            input: input.map(col),
            input2: input2.map(col),
            order_by: Vec::new(),
            param,
            interpolation: None,
            alias: alias.into(),
        }
    }

    /// A test relation split into morsels: an Int64 group key `k` (dups spanning morsels,
    /// nulls), a Float64 value `v` (with a null), an Int64 order key `o`, and a Boolean `b`.
    fn agg_morsels() -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Float64, true),
            Field::new("o", DataType::Int64, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        // (k, v, o, b) columns for one morsel.
        type Chunk = (
            Vec<Option<i64>>,
            Vec<Option<f64>>,
            Vec<Option<i64>>,
            Vec<Option<bool>>,
        );
        let chunks: Vec<Chunk> = vec![
            (
                vec![Some(1), Some(2), None, Some(3), Some(2)],
                vec![Some(10.0), Some(20.0), Some(30.0), None, Some(50.0)],
                vec![Some(5), Some(2), Some(9), Some(1), Some(7)],
                vec![Some(true), Some(false), Some(true), None, Some(true)],
            ),
            (
                vec![Some(3), Some(1), None, Some(2)],
                vec![Some(60.0), Some(70.0), Some(80.0), Some(90.0)],
                vec![Some(3), Some(8), Some(4), Some(6)],
                vec![Some(false), Some(true), Some(false), Some(true)],
            ),
            (
                vec![Some(1), Some(3), Some(3), Some(2), Some(4)],
                vec![Some(11.0), Some(21.0), Some(31.0), Some(41.0), Some(51.0)],
                vec![Some(0), Some(2), Some(2), Some(9), Some(3)],
                vec![Some(true), Some(true), Some(false), Some(false), Some(true)],
            ),
        ];
        chunks
            .into_iter()
            .map(|(k, v, o, b)| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(k)) as ArrayRef,
                        Arc::new(Float64Array::from(v)) as ArrayRef,
                        Arc::new(Int64Array::from(o)) as ArrayRef,
                        Arc::new(BooleanArray::from(b)) as ArrayRef,
                    ],
                )
                .unwrap()
            })
            .collect()
    }

    /// The single-node oracle: partial over the whole relation, finalize.
    fn single_node(
        group_keys: &[ProjectionItem],
        aggregates: &[AggregateItem],
        input: &[RecordBatch],
    ) -> RecordBatch {
        let whole = ops::materialize(input).unwrap();
        let partial = ops::eval_partial(&whole, group_keys, aggregates).unwrap();
        let funcs = ops::agg_funcs(aggregates);
        let cols = agg::finalize(&funcs, &partial).unwrap();
        ops::build_agg_batch(group_keys, aggregates, &partial.group_columns, &cols).unwrap()
    }

    /// The distributed pipeline over `map_partitions` map tasks and `n` reducers.
    fn distributed(
        group_keys: &[ProjectionItem],
        aggregates: &[AggregateItem],
        map_partitions: &[Vec<RecordBatch>],
        n: usize,
    ) -> Vec<RecordBatch> {
        // Map: each partition -> partial state batch.
        let map_partials: Vec<RecordBatch> = map_partitions
            .iter()
            .map(|p| partial_aggregate(group_keys, aggregates, p).unwrap())
            .collect();
        // Shuffle: route each map partial's rows to reducers by the group-key columns.
        let key_idx: Vec<usize> = (0..group_keys.len()).collect();
        let mut reduce_inputs: Vec<Vec<RecordBatch>> = vec![Vec::new(); n];
        for mp in &map_partials {
            let buckets = partition_batches(std::slice::from_ref(mp), &key_idx, n).unwrap();
            for (i, bucket) in buckets.into_iter().enumerate() {
                // Keep EVERY shard, including the empty ones: a real reducer receives one
                // (possibly zero-row) partial per map task, so `combine_finalize` must
                // tolerate a mix of empty and non-empty partial-state batches.
                reduce_inputs[i].extend(bucket);
            }
        }
        // Reduce: combine+finalize each reducer (its input is never an empty *list* — one
        // shard per map task — but may be all zero-row shards, which finalize to zero rows).
        reduce_inputs
            .into_iter()
            .filter(|inp| !inp.is_empty())
            .map(|inp| combine_finalize(group_keys, aggregates, &inp).unwrap())
            .collect()
    }

    /// Map from group-key string to the remaining (aggregate) column strings, over any
    /// number of output batches. `arrow`'s formatter stringifies every type (incl. list/map).
    fn result_map(batches: &[RecordBatch]) -> BTreeMap<String, Vec<String>> {
        use arrow::util::display::{ArrayFormatter, FormatOptions};
        let opts = FormatOptions::default();
        let mut out = BTreeMap::new();
        for b in batches {
            let fmts: Vec<ArrayFormatter> = b
                .columns()
                .iter()
                .map(|c| ArrayFormatter::try_new(c, &opts).unwrap())
                .collect();
            for r in 0..b.num_rows() {
                let key = fmts[0].value(r).to_string();
                let vals: Vec<String> = fmts[1..].iter().map(|f| f.value(r).to_string()).collect();
                assert!(
                    out.insert(key.clone(), vals).is_none(),
                    "duplicate group key {key} in output — a group was split across reducers"
                );
            }
        }
        out
    }

    /// The multiset of a formatted list/map's elements, sorted — so an order difference
    /// between single-node (relation order) and distributed (per-partition order) is not a
    /// false mismatch, but a *dropped or duplicated* element still is.
    fn as_sorted_tokens(s: &str) -> Option<Vec<String>> {
        let inner = s.strip_prefix('[').and_then(|x| x.strip_suffix(']'));
        let inner = inner.or_else(|| s.strip_prefix('{').and_then(|x| x.strip_suffix('}')))?;
        let mut toks: Vec<String> = if inner.trim().is_empty() {
            Vec::new()
        } else {
            inner.split(',').map(|t| t.trim().to_string()).collect()
        };
        toks.sort();
        Some(toks)
    }

    /// Compare two stringified values: element-multiset for list/map collections, numeric
    /// (tolerant) when both parse as f64, else exactly. Tolerates float summation-order and
    /// collection-order differences between combine orders — but not lost/duplicated data.
    fn values_match(a: &str, b: &str) -> bool {
        if let (Some(ta), Some(tb)) = (as_sorted_tokens(a), as_sorted_tokens(b)) {
            return ta == tb;
        }
        match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => {
                if x.is_nan() && y.is_nan() {
                    return true;
                }
                (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0)
            }
            _ => a == b,
        }
    }

    fn assert_dist_matches_single_node(
        group_keys: &[ProjectionItem],
        aggregates: &[AggregateItem],
        label: &str,
    ) {
        let morsels = agg_morsels();
        let want = result_map(&[single_node(group_keys, aggregates, &morsels)]);
        // A few map-partition splits x reducer counts, including a count that does not
        // divide the group count and a single reducer.
        let map_splits: Vec<Vec<Vec<RecordBatch>>> = vec![
            vec![morsels.clone()],                              // 1 map task
            vec![morsels[..1].to_vec(), morsels[1..].to_vec()], // 2 map tasks
            morsels.iter().map(|m| vec![m.clone()]).collect(),  // 1 map task per morsel
        ];
        for (mi, maps) in map_splits.iter().enumerate() {
            for n in [1usize, 2, 3, 7, 64] {
                let got = result_map(&distributed(group_keys, aggregates, maps, n));
                assert_eq!(
                    got.keys().collect::<Vec<_>>(),
                    want.keys().collect::<Vec<_>>(),
                    "{label}: group-key set differs (map_split={mi}, reducers={n})"
                );
                for (k, wv) in &want {
                    let gv = &got[k];
                    assert_eq!(wv.len(), gv.len(), "{label}: arity for key {k}");
                    for (wc, gc) in wv.iter().zip(gv) {
                        assert!(
                            values_match(wc, gc),
                            "{label}: key {k} value {gc:?} != single-node {wc:?} \
                             (map_split={mi}, reducers={n})"
                        );
                    }
                }
            }
        }
    }

    /// Every scalar aggregate: the distributed pipeline equals the single-node oracle across
    /// {1,2,3,7,64} reducers and several map-partition splits. This exercises the wire-format
    /// state arity (`agg_widths`/`state_arity`), the shuffle disjointness, and combine.
    #[test]
    fn every_aggregate_survives_the_distributed_pipeline() {
        let g = gk("k");
        let cases: Vec<(&str, Vec<AggregateItem>)> = vec![
            (
                "count_star",
                vec![agg(AggFunc::CountStar, None, None, None, "a")],
            ),
            (
                "count",
                vec![agg(AggFunc::Count, Some("v"), None, None, "a")],
            ),
            (
                "count_distinct",
                vec![agg(AggFunc::CountDistinct, Some("k"), None, None, "a")],
            ),
            ("sum", vec![agg(AggFunc::Sum, Some("v"), None, None, "a")]),
            ("min", vec![agg(AggFunc::Min, Some("v"), None, None, "a")]),
            ("max", vec![agg(AggFunc::Max, Some("v"), None, None, "a")]),
            ("mean", vec![agg(AggFunc::Mean, Some("v"), None, None, "a")]),
            ("var", vec![agg(AggFunc::Var, Some("v"), None, None, "a")]),
            (
                "stddev",
                vec![agg(AggFunc::Stddev, Some("v"), None, None, "a")],
            ),
            (
                "median",
                vec![agg(AggFunc::Median, Some("v"), None, None, "a")],
            ),
            (
                "quantile",
                vec![agg(AggFunc::Quantile, Some("v"), None, Some(0.25), "a")],
            ),
            (
                "bool_and",
                vec![agg(AggFunc::BoolAnd, Some("b"), None, None, "a")],
            ),
            (
                "bool_or",
                vec![agg(AggFunc::BoolOr, Some("b"), None, None, "a")],
            ),
            ("mode", vec![agg(AggFunc::Mode, Some("o"), None, None, "a")]),
            (
                "arg_min",
                vec![agg(AggFunc::ArgMin, Some("v"), Some("o"), None, "a")],
            ),
            (
                "arg_max",
                vec![agg(AggFunc::ArgMax, Some("v"), Some("o"), None, "a")],
            ),
            (
                "product",
                vec![agg(AggFunc::Product, Some("v"), None, None, "a")],
            ),
            (
                "bit_and",
                vec![agg(AggFunc::BitAnd, Some("o"), None, None, "a")],
            ),
            (
                "bit_or",
                vec![agg(AggFunc::BitOr, Some("o"), None, None, "a")],
            ),
            (
                "bit_xor",
                vec![agg(AggFunc::BitXor, Some("o"), None, None, "a")],
            ),
            (
                "covar_pop",
                vec![agg(AggFunc::CovarPop, Some("v"), Some("o"), None, "a")],
            ),
            (
                "covar_samp",
                vec![agg(AggFunc::CovarSamp, Some("v"), Some("o"), None, "a")],
            ),
            (
                "corr",
                vec![agg(AggFunc::Corr, Some("v"), Some("o"), None, "a")],
            ),
            (
                "skewness",
                vec![agg(AggFunc::Skewness, Some("v"), None, None, "a")],
            ),
            (
                "kurtosis",
                vec![agg(AggFunc::Kurtosis, Some("v"), None, None, "a")],
            ),
            // The W0 parameter forms: each rides an existing state, so the pipeline must
            // carry it exactly as it carries the default form.
            (
                "quantile_nearest",
                vec![AggregateItem {
                    interpolation: Some(bc_ir::QuantileInterpolation::Nearest),
                    ..agg(AggFunc::Quantile, Some("v"), None, Some(0.3), "a")
                }],
            ),
            (
                "quantile_midpoint",
                vec![AggregateItem {
                    interpolation: Some(bc_ir::QuantileInterpolation::Midpoint),
                    ..agg(AggFunc::Quantile, Some("v"), None, Some(0.1234), "a")
                }],
            ),
            (
                "arg_min_null",
                vec![agg(AggFunc::ArgMinNull, Some("v"), Some("o"), None, "a")],
            ),
            (
                "arg_max_null",
                vec![agg(AggFunc::ArgMaxNull, Some("v"), Some("o"), None, "a")],
            ),
            (
                "skewness_pop",
                vec![agg(AggFunc::SkewnessPop, Some("v"), None, None, "a")],
            ),
            (
                "modes",
                vec![agg(AggFunc::Modes, Some("o"), None, None, "a")],
            ),
            // Order-sensitive collection outputs: distributed may reorder, but must never
            // drop or duplicate an element (compared as a sorted multiset).
            (
                "list_agg",
                vec![agg(AggFunc::ListAgg, Some("o"), None, None, "a")],
            ),
            (
                "histogram",
                vec![agg(AggFunc::Histogram, Some("o"), None, None, "a")],
            ),
            (
                "multi",
                vec![
                    agg(AggFunc::Sum, Some("v"), None, None, "s"),
                    agg(AggFunc::Mean, Some("v"), None, None, "m"),
                    agg(AggFunc::Var, Some("v"), None, None, "vr"),
                    agg(AggFunc::ArgMax, Some("v"), Some("o"), None, "am"),
                    agg(AggFunc::Corr, Some("v"), Some("o"), None, "cr"),
                    agg(AggFunc::CountStar, None, None, None, "c"),
                ],
            ),
        ];
        for (label, aggs) in &cases {
            assert_dist_matches_single_node(&g, aggs, label);
        }
    }

    /// Float group keys that group-equal but bit-differ (`-0.0`/`0.0`), all-NaN, and NULL
    /// keys must land in one group each — the shuffle must route them exactly as single-node
    /// grouping does. A split here returns more groups distributed than single-node.
    #[test]
    fn dictionary_group_keys_route_identically() {
        // The distributed hazard a dictionary creates is specific: bucket assignment reads a
        // hash of the key column, and a dictionary's *codes* are assigned per batch. Two
        // morsels that both contain "a" can encode it as code 0 and code 1, so anything that
        // hashes the physical key rather than the logical value sends one "a" to one reducer
        // and the other "a" to another -- and the query returns two groups where the oracle
        // returns one. That is invariant #7's failure mode, and it is invisible single-node:
        // it needs `partition_batches` and more than one reducer to appear at all.
        //
        // The two morsels below are built with *deliberately disagreeing* code assignments,
        // which is what makes this adversarial rather than incidental. Nulls are included
        // because a null key routes by `NULL_HASH` and has its own encoding in a dictionary.
        //
        // It passes today, and the reason is worth stating rather than assuming: the hazard
        // cannot currently arise, because `partial_aggregate` evaluates its group keys through
        // `Expr::eval`, which decodes a dictionary at the `Col` leaf — so the key column
        // `partition_batches` hashes is already `Utf8` and the codes never reach the hash. The
        // shuffle is therefore safe *by construction* rather than by handling dictionaries.
        //
        // That construction is what `rfc-streaming-executor.md` Proposal 3 changes, and this
        // test is the tripwire for it: preserve the encoding far enough that a dictionary
        // reaches the hash and the group count goes wrong here, at more than one reducer, in
        // the one place that is invisible single-node.
        let dict_of = |vals: Vec<Option<&str>>, order: Vec<Option<&str>>| -> ArrayRef {
            let keys: Vec<Option<i32>> = vals
                .iter()
                .map(|v| v.map(|s| order.iter().position(|d| *d == Some(s)).unwrap() as i32))
                .collect();
            Arc::new(
                arrow::array::DictionaryArray::<arrow::datatypes::Int32Type>::try_new(
                    arrow::array::Int32Array::from(keys),
                    Arc::new(arrow::array::StringArray::from(order)) as ArrayRef,
                )
                .unwrap(),
            )
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "k",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("v", DataType::Int64, true),
        ]));
        let morsels: Vec<RecordBatch> = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    // "a" is code 0 here.
                    dict_of(
                        vec![Some("a"), Some("b"), None, Some("a")],
                        vec![Some("a"), Some("b")],
                    ),
                    Arc::new(Int64Array::from(vec![
                        Some(1i64),
                        Some(2),
                        Some(3),
                        Some(4),
                    ])) as ArrayRef,
                ],
            )
            .unwrap(),
            RecordBatch::try_new(
                schema,
                vec![
                    // ... and code 1 here, for the same value.
                    dict_of(
                        vec![Some("a"), Some("b"), None, Some("b")],
                        vec![Some("b"), Some("a")],
                    ),
                    Arc::new(Int64Array::from(vec![
                        Some(5i64),
                        Some(6),
                        Some(7),
                        Some(8),
                    ])) as ArrayRef,
                ],
            )
            .unwrap(),
        ];

        let g = gk("k");
        let aggs = vec![
            agg(AggFunc::Sum, Some("v"), None, None, "s"),
            agg(AggFunc::CountStar, None, None, None, "c"),
        ];
        let want = result_map(&[single_node(&g, &aggs, &morsels)]);
        // {a, b, NULL} -- three groups, whichever codes happened to be assigned.
        assert_eq!(
            want.len(),
            3,
            "single-node group count over dictionary keys"
        );

        for n in [1usize, 2, 3, 7, 64] {
            let maps = vec![morsels[..1].to_vec(), morsels[1..].to_vec()];
            let got = result_map(&distributed(&g, &aggs, &maps, n));
            assert_eq!(
                got.len(),
                want.len(),
                "reducers={n}: distributed split a dictionary-keyed group the single-node \
                 oracle merged — the two morsels encode the same value under different codes"
            );
            for (k, wv) in &want {
                for (wc, gc) in wv.iter().zip(&got[k]) {
                    assert!(
                        values_match(wc, gc),
                        "reducers={n} key {k}: {gc:?} != {wc:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn edge_float_group_keys_route_identically() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Float64, true),
            Field::new("v", DataType::Float64, true),
        ]));
        let nan = f64::NAN;
        let chunks: Vec<FloatChunk> = vec![
            (
                vec![Some(0.0), Some(-0.0), Some(nan), None, Some(1.0)],
                vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)],
            ),
            (
                vec![Some(-0.0), Some(0.0), Some(nan), None, Some(1.0)],
                vec![Some(6.0), Some(7.0), Some(8.0), Some(9.0), Some(10.0)],
            ),
        ];
        let morsels: Vec<RecordBatch> = chunks
            .into_iter()
            .map(|(k, v)| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Float64Array::from(k)) as ArrayRef,
                        Arc::new(Float64Array::from(v)) as ArrayRef,
                    ],
                )
                .unwrap()
            })
            .collect();
        let g = gk("k");
        let aggs = vec![
            agg(AggFunc::Sum, Some("v"), None, None, "s"),
            agg(AggFunc::CountStar, None, None, None, "c"),
        ];
        let want = result_map(&[single_node(&g, &aggs, &morsels)]);
        // 0.0/-0.0 collapse to one group, all NaN to one, all NULL to one, plus 1.0.
        assert_eq!(
            want.len(),
            4,
            "single-node group count over edge float keys"
        );
        for n in [1usize, 2, 3, 7, 64] {
            let maps = vec![morsels[..1].to_vec(), morsels[1..].to_vec()];
            let got = result_map(&distributed(&g, &aggs, &maps, n));
            assert_eq!(
                got.len(),
                want.len(),
                "reducers={n}: distributed split an edge-key group the single-node oracle merged"
            );
            for (k, wv) in &want {
                for (wc, gc) in wv.iter().zip(&got[k]) {
                    assert!(
                        values_match(wc, gc),
                        "reducers={n} key {k}: {gc:?} != {wc:?}"
                    );
                }
            }
        }
    }

    /// A keyed relation split across several morsels.
    fn keyed_morsels() -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        // Repeating keys, nulls, and uneven morsel sizes — the shapes a shuffle must
        // route identically no matter how the relation happens to be chunked.
        let chunks: Vec<IntChunk> = vec![
            (
                vec![Some(1), Some(2), None, Some(3), Some(2)],
                vec![Some(10), Some(20), Some(30), Some(40), Some(50)],
            ),
            (vec![Some(3), Some(1)], vec![Some(60), Some(70)]),
            (
                vec![Some(7), None, Some(2), Some(9)],
                vec![Some(80), Some(90), Some(100), Some(110)],
            ),
        ];
        chunks
            .into_iter()
            .map(|(k, v)| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(k)) as ArrayRef,
                        Arc::new(Int64Array::from(v)) as ArrayRef,
                    ],
                )
                .unwrap()
            })
            .collect()
    }

    /// `partition_batches` buckets straight from the morsels (gathering each row once)
    /// instead of concatenating the relation and gathering it again. The two must agree
    /// **exactly** — same buckets, same contents, same row order within each bucket —
    /// because a reducer's result depends on it. This pins that equivalence against the
    /// materialize-then-`partition_by_keys` form it replaced.
    #[test]
    fn partition_batches_matches_materialize_then_partition() {
        let morsels = keyed_morsels();
        for parts in [1usize, 2, 3, 8] {
            let got = partition_batches(&morsels, &[0], parts).unwrap();

            let combined = ops::materialize(&morsels).unwrap();
            let want = shuffle::partition_by_keys(&combined, &[0], parts).unwrap();

            assert_eq!(got.len(), want.len(), "bucket count (parts={parts})");
            for (bucket, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.len(), 1, "one batch per bucket");
                assert_eq!(
                    &g[0], w,
                    "bucket {bucket} of {parts} differs from the concatenated shuffle"
                );
            }
        }
    }

    // ----------------------------------------------------------------------------------
    // The distributed *spilling* reduce (`combine_finalize_spilling`, reading partials from
    // on-disk shuffle files under a byte budget) MUST equal the in-memory reduce and the
    // single-node oracle — the mergeable invariant holding out-of-core. A tiny budget forces
    // real grace partitioning (and its recursion) rather than an in-memory shortcut.
    // ----------------------------------------------------------------------------------
    use std::sync::atomic::{AtomicU64, Ordering};

    static SPILL_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    /// A private scratch dir for one spill-reduce test, removed on drop.
    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new() -> Self {
            let seq = SPILL_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("bc-dist-spill-{}-{seq}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            ScratchDir(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Write partial-state batches to an Arrow-IPC stream file (the format the shuffle uses).
    fn write_ipc_stream(path: &Path, batches: &[RecordBatch]) {
        use arrow::ipc::writer::StreamWriter;
        let file = std::fs::File::create(path).unwrap();
        let mut w = StreamWriter::try_new(file, &batches[0].schema()).unwrap();
        for b in batches {
            w.write(b).unwrap();
        }
        w.finish().unwrap();
    }

    /// The distributed pipeline over `map_partitions` map tasks and `n` reducers, but each
    /// reducer's partials are written to on-disk IPC files and reduced by the *spilling*
    /// `combine_finalize_spilling` under `budget`. Mirrors [`distributed`].
    fn distributed_spilling(
        group_keys: &[ProjectionItem],
        aggregates: &[AggregateItem],
        map_partitions: &[Vec<RecordBatch>],
        n: usize,
        budget: usize,
        scratch: &Path,
    ) -> Vec<RecordBatch> {
        let map_partials: Vec<RecordBatch> = map_partitions
            .iter()
            .map(|p| partial_aggregate(group_keys, aggregates, p).unwrap())
            .collect();
        let key_idx: Vec<usize> = (0..group_keys.len()).collect();
        // reducer -> list of on-disk file paths (one per mapper).
        let mut reduce_paths: Vec<Vec<PathBuf>> = vec![Vec::new(); n];
        for (mi, mp) in map_partials.iter().enumerate() {
            let buckets = partition_batches(std::slice::from_ref(mp), &key_idx, n).unwrap();
            for (ri, bucket) in buckets.into_iter().enumerate() {
                let path = scratch.join(format!("m{mi}_r{ri}.arrow"));
                write_ipc_stream(&path, &bucket);
                reduce_paths[ri].push(path);
            }
        }
        reduce_paths
            .into_iter()
            .filter_map(|paths| {
                let out = combine_finalize_spilling(
                    group_keys, aggregates, &paths, budget, scratch, None,
                )
                .unwrap();
                (out.num_rows() > 0).then_some(out)
            })
            .collect()
    }

    /// A staging file truncated exactly between two batches decodes cleanly with its tail
    /// gone. The spilling reduce must refuse it rather than return fewer groups (BT-033).
    #[test]
    fn a_staging_file_truncated_at_a_batch_boundary_is_refused() {
        let g = gk("k");
        let aggs = vec![agg(AggFunc::Sum, Some("v"), None, None, "a")];
        let partials: Vec<RecordBatch> = agg_morsels()
            .iter()
            .map(|m| partial_aggregate(&g, &aggs, std::slice::from_ref(m)).unwrap())
            .collect();
        assert!(
            partials.len() >= 2,
            "the fixture needs two batches to cut between"
        );
        let scratch = ScratchDir::new();
        let path = scratch.0.join("gather-0.arrow");
        write_ipc_stream(&path, &partials);
        let whole = combine_finalize_spilling(
            &g,
            &aggs,
            std::slice::from_ref(&path),
            1 << 20,
            &scratch.0,
            None,
        );
        assert!(whole.is_ok(), "an intact file must reduce");

        // Cut just after the first batch: drop the rest and the end-of-stream marker.
        let first_len = {
            let probe = scratch.0.join("probe.arrow");
            write_ipc_stream(&probe, &partials[..1]);
            std::fs::metadata(&probe).unwrap().len() as usize - IPC_EOS.len()
        };
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..first_len]).unwrap();
        // Positive control: the format itself reads the cut file without complaint.
        let file = std::fs::File::open(&path).unwrap();
        let read: usize = StreamReader::try_new(file, None)
            .unwrap()
            .map(|b| b.unwrap().num_rows())
            .sum();
        assert_eq!(
            read,
            partials[0].num_rows(),
            "the cut must land on a batch boundary"
        );

        let err = combine_finalize_spilling(&g, &aggs, &[path], 1 << 20, &scratch.0, None)
            .expect_err("a truncated staging file must not reduce to fewer groups");
        assert!(err.to_string().contains("end-of-stream"), "{err}");
    }

    /// An ordered `list_agg` is compared **exactly**, element order included: that order is
    /// the whole contract, so the sorted-multiset comparison the unordered form gets would
    /// pass a list that came back in arrival order. Every map split, reducer count and spill
    /// budget must reproduce the single-node list byte for byte -- including ties on the key
    /// (group 3 has two rows at `o = 2`) and a null value.
    #[test]
    fn ordered_list_agg_is_identical_on_every_distributed_path() {
        let g = gk("k");
        let ordered = |key: &str, descending: bool, nulls_first: bool| AggregateItem {
            order_by: vec![bc_ir::SortKey {
                expr: bc_expr::Expr::Col { name: key.into() },
                descending,
                nulls_first,
            }],
            ..agg(AggFunc::ListAgg, Some("v"), None, None, "a")
        };
        let cases = [
            ("asc", vec![ordered("o", false, false)]),
            ("desc_nulls_first", vec![ordered("o", true, true)]),
            // A boolean key ties almost every row, so the value tiebreak decides the order.
            ("tied_bool_key", vec![ordered("b", true, false)]),
        ];
        let morsels = agg_morsels();
        let map_splits: Vec<Vec<Vec<RecordBatch>>> = vec![
            vec![morsels.clone()],
            vec![morsels[..1].to_vec(), morsels[1..].to_vec()],
            morsels.iter().map(|m| vec![m.clone()]).collect(),
        ];
        for (label, aggs) in &cases {
            let want = result_map(&[single_node(&g, aggs, &morsels)]);
            // Positive control: the key really orders the list, so an arrival-order answer
            // could not pass. Group 3's rows arrive as [null, 60, 21, 31] with `o` [1, 3, 2, 2].
            if *label == "asc" {
                assert_eq!(want["3"], vec!["[, 21.0, 31.0, 60.0]".to_string()]);
            }
            for maps in &map_splits {
                for n in [1usize, 2, 3, 7] {
                    let got = result_map(&distributed(&g, aggs, maps, n));
                    assert_eq!(got, want, "{label}: reducers={n}");
                    for budget in [1usize, 1 << 20] {
                        let scratch = ScratchDir::new();
                        let got = result_map(&distributed_spilling(
                            &g, aggs, maps, n, budget, &scratch.0,
                        ));
                        assert_eq!(got, want, "{label}: spilled reducers={n} budget={budget}");
                    }
                }
            }
        }
    }

    /// An ordered `list_agg` keyed by a `DECIMAL(38, 18)` whose magnitudes differ between
    /// morsels. The partials compare row-encoded keys by `memcmp`, so every morsel's key must be
    /// encoded from the same type. When the sort-key narrowing read the values, the morsel of
    /// small keys was encoded as `Int64` and the morsel of large ones as `Decimal128`, and the
    /// finalized list came back misordered with no error.
    #[test]
    fn ordered_list_agg_on_a_wide_decimal_key_mixing_magnitudes_is_ordered() {
        use arrow::array::Decimal128Array;
        let morsel = |v: Vec<i64>, d: Vec<i128>| {
            let dec = Decimal128Array::from_iter_values(d.into_iter().map(|x| x * 10_i128.pow(16)))
                .with_precision_and_scale(38, 18)
                .unwrap();
            RecordBatch::try_from_iter(vec![
                (
                    "k",
                    Arc::new(Int64Array::from(vec![1_i64; v.len()])) as ArrayRef,
                ),
                ("v", Arc::new(Int64Array::from(v)) as ArrayRef),
                ("d", Arc::new(dec) as ArrayRef),
            ])
            .unwrap()
        };
        // Keys in hundredths: 5.00, 0.50, 9.00 fit an `i64` once scaled; 12, 10.5, 11 do not.
        let small = morsel(vec![1, 2, 3], vec![500, 50, 900]);
        let large = morsel(vec![4, 5, 6], vec![1_200, 1_050, 1_100]);
        let g = gk("k");
        for (descending, expect) in [(false, "[2, 1, 3, 5, 6, 4]"), (true, "[4, 6, 5, 3, 1, 2]")] {
            let aggs = vec![AggregateItem {
                order_by: vec![bc_ir::SortKey {
                    expr: col("d"),
                    descending,
                    nulls_first: false,
                }],
                ..agg(AggFunc::ListAgg, Some("v"), None, None, "a")
            }];
            let both = [small.clone(), large.clone()];
            let want = result_map(&[single_node(&g, &aggs, &both)]);
            assert_eq!(want["1"], vec![expect.to_string()], "oracle");
            // One map task over both morsels (partialled per morsel, then combined), and one
            // map task per morsel in either order.
            let splits = [
                vec![both.to_vec()],
                vec![vec![small.clone()], vec![large.clone()]],
                vec![vec![large.clone()], vec![small.clone()]],
            ];
            for maps in &splits {
                let got = result_map(&distributed(&g, &aggs, maps, 1));
                assert_eq!(got, want, "descending={descending}");
            }
        }
    }

    #[test]
    fn spilling_reduce_matches_single_node() {
        let g = gk("k");
        // A representative mix: constant-state, value-list (median/quantile/mode), a
        // collection output, and a multi-aggregate row — each must merge identically
        // out-of-core.
        let cases: Vec<(&str, Vec<AggregateItem>)> = vec![
            ("sum", vec![agg(AggFunc::Sum, Some("v"), None, None, "a")]),
            (
                "count_star",
                vec![agg(AggFunc::CountStar, None, None, None, "a")],
            ),
            (
                "count_distinct",
                vec![agg(AggFunc::CountDistinct, Some("k"), None, None, "a")],
            ),
            ("mean", vec![agg(AggFunc::Mean, Some("v"), None, None, "a")]),
            ("var", vec![agg(AggFunc::Var, Some("v"), None, None, "a")]),
            (
                "median",
                vec![agg(AggFunc::Median, Some("v"), None, None, "a")],
            ),
            (
                "quantile",
                vec![agg(AggFunc::Quantile, Some("v"), None, Some(0.25), "a")],
            ),
            ("mode", vec![agg(AggFunc::Mode, Some("o"), None, None, "a")]),
            (
                "list_agg",
                vec![agg(AggFunc::ListAgg, Some("o"), None, None, "a")],
            ),
            (
                "multi",
                vec![
                    agg(AggFunc::Sum, Some("v"), None, None, "s"),
                    agg(AggFunc::Mean, Some("v"), None, None, "m"),
                    agg(AggFunc::Median, Some("v"), None, None, "md"),
                    agg(AggFunc::CountStar, None, None, None, "c"),
                ],
            ),
        ];
        let morsels = agg_morsels();
        let map_splits: Vec<Vec<Vec<RecordBatch>>> = vec![
            vec![morsels.clone()],
            vec![morsels[..1].to_vec(), morsels[1..].to_vec()],
            morsels.iter().map(|m| vec![m.clone()]).collect(),
        ];
        for (label, aggs) in &cases {
            let want = result_map(&[single_node(&g, aggs, &morsels)]);
            for maps in &map_splits {
                for n in [1usize, 2, 3, 7] {
                    // Budget of 1 byte forces the deepest grace partitioning + recursion; a
                    // larger one exercises the single-partition merge. Both must agree.
                    for budget in [1usize, 64, 1 << 20] {
                        let scratch = ScratchDir::new();
                        let got = result_map(&distributed_spilling(
                            &g, aggs, maps, n, budget, &scratch.0,
                        ));
                        assert_eq!(
                            got.keys().collect::<Vec<_>>(),
                            want.keys().collect::<Vec<_>>(),
                            "{label}: group-key set differs (reducers={n}, budget={budget})"
                        );
                        for (k, wv) in &want {
                            let gv = &got[k];
                            assert_eq!(wv.len(), gv.len(), "{label}: arity for key {k}");
                            for (wc, gc) in wv.iter().zip(gv) {
                                assert!(
                                    values_match(wc, gc),
                                    "{label}: key {k} value {gc:?} != single-node {wc:?} \
                                     (reducers={n}, budget={budget})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// An empty reducer (all-empty shuffle files) spills to a zero-row result, not an error —
    /// the disk reducer must tolerate the all-empty-shard case the same as the in-memory fold.
    #[test]
    fn spilling_reduce_all_empty_is_zero_rows() {
        let g = gk("k");
        let aggs = vec![agg(AggFunc::Sum, Some("v"), None, None, "a")];
        let scratch = ScratchDir::new();
        // One empty partial (zero-row) written to disk.
        let empty = agg_morsels()[0].slice(0, 0);
        let partial = partial_aggregate(&g, &aggs, &[empty]).unwrap();
        let path = scratch.0.join("empty.arrow");
        write_ipc_stream(&path, &[partial]);
        let out = combine_finalize_spilling(&g, &aggs, &[path], 1, &scratch.0, None).unwrap();
        assert_eq!(out.num_rows(), 0, "an all-empty reducer yields zero rows");
    }

    /// `(k, v)` Int64 map partitions for the integer-`SUM` tests.
    fn int_partitions(parts: &[IntChunk]) -> Vec<Vec<RecordBatch>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        parts
            .iter()
            .map(|(k, v)| {
                vec![RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(k.clone())) as ArrayRef,
                        Arc::new(Int64Array::from(v.clone())) as ArrayRef,
                    ],
                )
                .unwrap()]
            })
            .collect()
    }

    /// F212, composed through the real distributed primitives: a map task holding
    /// `{i64::MAX, 1}` for a group and another holding `{-2}` total `i64::MAX - 1`, which
    /// fits. The map-side partial of the first does not fit an `i64`, and before the 128-bit
    /// partial state `partial_aggregate` raised there -- so the query failed distributed and
    /// succeeded single-node. Every reducer count, the in-memory and the spilling reduce,
    /// grouped (with a null-holding and an all-null group) and global, must give the
    /// single-node answer, and the answer column must be `Int64`.
    #[test]
    fn an_int_sum_whose_map_partial_overflows_matches_single_node() {
        let parts: Vec<IntChunk> = vec![
            (
                vec![Some(1), Some(2), Some(3), Some(1)],
                vec![Some(i64::MAX), Some(-7), None, Some(1)],
            ),
            (vec![Some(1), Some(2), Some(3)], vec![Some(-2), None, None]),
        ];
        let partitions = int_partitions(&parts);
        let whole: Vec<RecordBatch> = partitions.iter().flatten().cloned().collect();
        let aggs = vec![agg(AggFunc::Sum, Some("v"), None, None, "s")];
        // A global aggregate has one reducer by construction; a keyed one is tried at several.
        for (g, reducers) in [(gk("k"), 3), (Vec::new(), 1)] {
            let want = result_map(&[single_node(&g, &aggs, &whole)]);
            for n in 1..=reducers {
                let got = distributed(&g, &aggs, &partitions, n);
                for b in &got {
                    assert_eq!(b.column(b.num_columns() - 1).data_type(), &DataType::Int64);
                }
                assert_eq!(result_map(&got), want, "in-memory reduce, {n} reducers");
                let scratch = ScratchDir::new();
                let got = distributed_spilling(&g, &aggs, &partitions, n, 1, &scratch.0);
                assert_eq!(result_map(&got), want, "spilling reduce, {n} reducers");
            }
        }
        let grouped = result_map(&[single_node(&gk("k"), &aggs, &whole)]);
        assert_eq!(grouped["1"], vec![(i64::MAX - 1).to_string()]);
        assert_eq!(grouped["2"], vec!["-7".to_string()]);
        assert_eq!(
            grouped["3"],
            vec![String::new()],
            "an all-null group is NULL"
        );
    }

    /// And the converse: a true total past `i64` raises on the distributed path too -- at
    /// the reducer's finalize, where the total is first known, even though every map
    /// partial on its own fits.
    #[test]
    fn an_int_sum_whose_true_total_overflows_raises_distributed() {
        let parts: Vec<IntChunk> = vec![
            (vec![Some(1)], vec![Some(i64::MAX)]),
            (vec![Some(1)], vec![Some(1)]),
        ];
        let partitions = int_partitions(&parts);
        let aggs = vec![agg(AggFunc::Sum, Some("v"), None, None, "s")];
        for g in [gk("k"), Vec::new()] {
            let map: Vec<RecordBatch> = partitions
                .iter()
                .map(|p| partial_aggregate(&g, &aggs, p).expect("each map partial fits"))
                .collect();
            // Every map partial fits, so in-process it is a bare `Int64`; on the wire it is
            // always the marked 128-bit form, so batches from different mappers share a schema.
            for m in &map {
                let DataType::Struct(f) = m.column(m.num_columns() - 1).data_type() else {
                    panic!(
                        "a SUM state crosses the boundary marked, got {:?}",
                        m.schema()
                    );
                };
                assert_eq!(f[0].name(), "__bc_int64_sum_i128");
            }
            let r = combine_finalize(&g, &aggs, &map);
            assert!(
                matches!(
                    r,
                    Err(InterpError::Runtime(bc_runtime::RuntimeError::SumOverflow))
                ),
                "got {r:?}"
            );
        }
    }
}
