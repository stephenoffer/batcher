//! Per-operator metrics for the streaming executor.
//!
//! The metrics are not telemetry — they are load-bearing. Kyber calibrates its cost
//! coefficients from `rows_in` and learns cardinalities from `rows_out`; Carbonite fits its
//! per-family memory model on `peak_bytes` and sizes admission, spill routing and buffer
//! reservation from it. A streaming executor that reported *nothing* would blind both; one that
//! reported *plausible-looking rubbish* would quietly corrupt what they learn, which is worse.
//! So this measures rather than guesses.
//!
//! Two things genuinely change meaning on this tier, and both are changes toward the truth:
//!
//! * **A join's `peak_bytes` no longer includes its probe side.** `OpMetric` documents the old
//!   behaviour as a consequence of the engine's shape — *"this is a batch engine, so a join
//!   materializes its probe input too rather than streaming it"* — and that is precisely the
//!   sentence this executor makes obsolete. The probe is a morsel at a time now, so a streamed
//!   join's peak is its build table plus one morsel. Reporting the old, larger number would make
//!   Carbonite reserve memory for a materialization that no longer happens.
//! * **An aggregate's `peak_bytes` no longer includes its input.** It folds incrementally, so
//!   its peak is its state (bounded by the group count) plus the result.
//!
//! `elapsed_ns` is the time spent *inside* an operator's own transform, summed over every morsel
//! and every worker that ran it — which is the honest reading of "this operator's own work" in a
//! pipelined model, where operators interleave and no wall-clock interval belongs to one alone.
//! A breaker's `elapsed_ns` is the driving thread's wall clock instead, and covers whatever it
//! pulled its input through. `cpu_ns` is the figure to compare operators by: see [`Clock`].

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use arrow::array::RecordBatch;
use bc_ir::RelOp;

use super::parallel::MIN_ROWS_TO_SHARD;
use crate::metrics::{execution_cpu_ns, ExecMetrics, OpMetric};

/// One operator's running counters. Atomics because every rayon worker running a shard of the
/// pipeline increments the *same* operator's counters.
struct Counters {
    /// A runtime join filter reduced this operator's input: see `ExecMetrics::runtime_filtered`.
    runtime_filtered: AtomicBool,
    rows_in: AtomicU64,
    rows_build: AtomicU64,
    rows_out: AtomicU64,
    /// Time inside a pipeline operator's own transforms, summed over workers, and a join's
    /// builds. Each ran on the thread that timed it, so it is both elapsed time and CPU; keeping
    /// one counter for the two matters because every worker adds to it on every morsel.
    busy_ns: AtomicU64,
    /// A breaker's wall clock, and its CPU ([`Clock`]). A lazy scan's wait on storage is wall
    /// too ([`Meter::waited`]).
    wall_ns: AtomicU64,
    cpu_ns: AtomicU64,
    /// Bytes of a join's resident build side: the relation and the table over it.
    build_bytes: AtomicU64,
    /// A high-water mark, not a sum: peak is the most this operator ever held at once.
    peak_bytes: AtomicU64,
    result_bytes: AtomicU64,
    /// Nanoseconds after the meter's epoch at which this operator's *first* morsel began, across
    /// every worker (a running `fetch_min`). Starts at `u64::MAX` so the first sample wins.
    span_start_ns: AtomicU64,
    /// Nanoseconds after the meter's epoch at which this operator's *last* morsel ended, across
    /// every worker (a running `fetch_max`).
    span_end_ns: AtomicU64,
    /// Which expression backend ran this operator, as an index into [`BACKENDS`]. Written once
    /// by an operator that actually compiles something; the default is `"interp"`, which is
    /// what every operator on this tier that does not JIT genuinely runs on.
    backend: AtomicU8,
    /// Whether part of this operator ran on the materializing executor and spilled there, and
    /// how much it wrote. Nothing on this tier spills by itself.
    spilled: AtomicBool,
    spill_bytes: AtomicU64,
}

/// The backend tags, indexed by the code stored in [`Counters::backend`]. Index 0 is the
/// default so an operator that never reports one reads as `"interp"`.
const BACKENDS: [&str; 3] = ["interp", "jit", "interp+jit"];

fn backend_code(tag: &str) -> u8 {
    BACKENDS.iter().position(|t| *t == tag).unwrap_or(0) as u8
}

impl Default for Counters {
    fn default() -> Self {
        Self {
            runtime_filtered: AtomicBool::new(false),
            rows_in: AtomicU64::new(0),
            rows_build: AtomicU64::new(0),
            rows_out: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            wall_ns: AtomicU64::new(0),
            cpu_ns: AtomicU64::new(0),
            build_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            result_bytes: AtomicU64::new(0),
            // The identity for `fetch_min`: any real timestamp replaces it. `0` would make every
            // operator appear to have started at the query's first instant.
            span_start_ns: AtomicU64::new(u64::MAX),
            span_end_ns: AtomicU64::new(0),
            backend: AtomicU8::new(0),
            spilled: AtomicBool::new(false),
            spill_bytes: AtomicU64::new(0),
        }
    }
}

thread_local! {
    /// Time this thread has spent in operators, for a [`Clock`] around work on one thread. A
    /// scan's wait on storage is part of it: that wall was not the breaker's own either.
    static CREDITED_HERE: Cell<u64> = const { Cell::new(0) };
}

/// Under this wall time, and under [`MIN_ROWS_TO_SHARD`] rows, a breaker ran on one thread.
const ONE_THREAD: Duration = Duration::from_millis(1);

/// Times one breaker, or one join's build: its wall clock, and the CPU that was its own.
///
/// A breaker drives the pipeline that feeds it, so its own CPU leaves out what the meter
/// credited to other operators meanwhile. Timing breakers by one thread's clock and pipelines by
/// the sum over workers made a filter look 9x dearer on 64 cores than the same filter on the
/// materializing executor.
///
/// Work that stayed on this thread is timed by its clock: always inside a shard (`workers` 1),
/// and for a breaker too small for a kernel to have spread. Any other is timed by the
/// execution's CPU ([`Meter::unclaimed_cpu`]), because the driving thread's clock says nothing
/// about what the pool did. That is a system call the kernel answers by adding up every thread;
/// two for each breaker, however small, cost TPC-DS at scale 1 about 5% on 64 cores.
pub(crate) struct Clock {
    wall: Instant,
    /// Wall time already spent on this breaker before `wall`.
    before: Duration,
    /// CPU credited by this thread, and by every thread, when the clock started.
    credited_here: u64,
    credited_ns: u64,
    workers: u64,
}

impl Clock {
    pub(crate) fn start(meter: Option<&Meter>, workers: usize) -> Self {
        Self {
            wall: Instant::now(),
            before: Duration::ZERO,
            credited_here: CREDITED_HERE.get(),
            credited_ns: meter.filter(|_| workers > 1).map_or(0, Meter::credited_ns),
            workers: workers.max(1) as u64,
        }
    }

    /// This clock, with `spent` more wall time: the breaker's earlier phases, whose CPU its
    /// shards have credited themselves ([`Meter::shard`]).
    pub(crate) fn after(mut self, spent: Duration) -> Self {
        self.before = spent;
        self
    }

    /// The wall time since the start.
    pub(crate) fn elapsed(&self) -> Duration {
        self.before + self.wall.elapsed()
    }

    /// The nanoseconds of CPU since the start that belong to no operator yet, for a breaker that
    /// handled `rows`.
    fn own_cpu(&self, meter: &Meter, rows: u64) -> u64 {
        let wall = self.wall.elapsed();
        let wall_ns = wall.as_nanos() as u64;
        let here = CREDITED_HERE.get().saturating_sub(self.credited_here);
        let small = wall < ONE_THREAD && rows < MIN_ROWS_TO_SHARD as u64;
        // A pipeline that ran on other threads was waited for here, so the wall is not its cost.
        let stayed_here = || meter.credited_ns().saturating_sub(self.credited_ns) <= here;
        if self.workers == 1 || (small && stayed_here()) {
            return wall_ns.saturating_sub(here);
        }
        meter.unclaimed_cpu(wall_ns.saturating_mul(self.workers))
    }
}

/// The execution's CPU at the last reading, and how much of it operators had been credited.
struct Reading {
    cpu_ns: u64,
    credited_ns: u64,
}

/// Per-operator counters for one plan, indexed by the pre-order `op_id` the control plane uses.
pub(crate) struct Meter {
    kinds: Vec<&'static str>,
    counters: Vec<Counters>,
    /// Plan-node address → `op_id`. The plan is borrowed and immobile for the whole execution,
    /// so its nodes' addresses are stable identities.
    ids: HashMap<usize, u32>,
    threads: u32,
    /// Where the next [`Self::unclaimed_cpu`] counts from.
    last: Mutex<Reading>,
    /// The instant the meter was created — the origin every operator's span is measured from.
    /// Spans need a *shared* origin to be comparable across workers, and an `Instant` per
    /// operator would give each its own.
    epoch: Instant,
}

impl Meter {
    /// Number every node pre-order — parents before children, children left to right — which is
    /// exactly the numbering `exec_seq`, `par::exec` and the Python control plane's
    /// `annotate_ops` all use. A metric keyed by a different id is a metric attributed to the
    /// wrong operator.
    pub(crate) fn new(plan: &RelOp, threads: u32) -> Self {
        let mut kinds = Vec::new();
        let mut ids = HashMap::new();
        assign(plan, &mut kinds, &mut ids);
        let counters = (0..kinds.len()).map(|_| Counters::default()).collect();
        Self {
            kinds,
            counters,
            ids,
            threads,
            last: Mutex::new(Reading {
                cpu_ns: if threads > 1 { execution_cpu_ns() } else { 0 },
                credited_ns: 0,
            }),
            epoch: Instant::now(),
        }
    }

    /// CPU credited to operators so far.
    ///
    /// Added up when a breaker asks, rather than kept as a running total: every worker would
    /// write that one counter on every morsel.
    fn credited_ns(&self) -> u64 {
        let of =
            |c: &Counters| c.busy_ns.load(Ordering::Relaxed) + c.cpu_ns.load(Ordering::Relaxed);
        self.counters.iter().map(of).sum()
    }

    /// The execution's CPU since the last reading that no operator has been credited, up to
    /// `most`. The caller credits it.
    ///
    /// Counting from the last reading rather than from the breaker's start saves a second system
    /// call, and gives each nanosecond to one breaker when two run side by side.
    fn unclaimed_cpu(&self, most: u64) -> u64 {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        let cpu_ns = execution_cpu_ns();
        let credited_ns = self.credited_ns();
        let used = cpu_ns.saturating_sub(last.cpu_ns);
        let own = used
            .saturating_sub(credited_ns.saturating_sub(last.credited_ns))
            .min(most);
        *last = Reading {
            cpu_ns,
            credited_ns: credited_ns + own,
        };
        own
    }

    /// Widen an operator's wall span to cover a unit of work that just finished after
    /// `elapsed_ns` of transform time.
    ///
    /// The span is what makes an occupancy figure possible on this tier. `elapsed_ns` alone is
    /// *busy* time summed over every worker and every morsel; dividing it by itself yields
    /// `1/threads` for every operator of every query, which is the constant this tier used to
    /// report as CPU utilization. Dividing it by the wall interval the operator actually
    /// occupied, times the worker count, yields the real figure.
    ///
    /// The end is read now and the start derived by subtraction, because the callers already
    /// time their own transforms and threading a start instant through every one of them would
    /// buy nothing: `Instant::now()` is a vDSO read, so the cost here is nanoseconds per
    /// morsel against transforms measured in microseconds and up.
    fn mark_span(&self, op: u32, elapsed_ns: u64) {
        let c = &self.counters[op as usize];
        let end = self.epoch.elapsed().as_nanos() as u64;
        c.span_start_ns
            .fetch_min(end.saturating_sub(elapsed_ns), Ordering::Relaxed);
        c.span_end_ns.fetch_max(end, Ordering::Relaxed);
    }

    /// This node's `op_id`.
    /// Mark `plan`'s node as fed rows a runtime join filter reduced. A node this meter does not
    /// number is ignored.
    pub(crate) fn mark_runtime_filtered(&self, plan: &RelOp) {
        if let Some(&id) = self.ids.get(&(plan as *const RelOp as usize)) {
            self.counters[id as usize]
                .runtime_filtered
                .store(true, Ordering::Relaxed);
        }
    }

    /// Whether `plan` is a node this meter numbers.
    pub(crate) fn numbers(&self, plan: &RelOp) -> bool {
        self.ids.contains_key(&(plan as *const RelOp as usize))
    }

    pub(crate) fn id(&self, plan: &RelOp) -> u32 {
        self.ids[&(plan as *const RelOp as usize)]
    }

    /// Record one morsel through a pipeline operator: rows in, rows out, and the nanoseconds
    /// its own transform took.
    pub(crate) fn morsel(&self, op: u32, rows_in: u64, out: &RecordBatch, elapsed_ns: u64) {
        let bytes = crate::batch_bytes(std::slice::from_ref(out));
        self.morsel_counted(op, rows_in, out.num_rows() as u64, bytes, elapsed_ns);
    }

    /// [`Self::morsel`] for a filter whose kept rows were never gathered, because the filter
    /// stacked on it consumed its mask instead (`pipeline::filter_stream`).
    ///
    /// Rows in and out are exact. The bytes are the input's in proportion to the rows kept —
    /// what the gathered morsel would have weighed, to within the variance of row width — so the
    /// per-family bytes-per-row the memory model learns from filters is the one an unfused run
    /// reports, rather than a zero for a relation that was simply never built.
    pub(crate) fn morsel_ungathered(
        &self,
        op: u32,
        rows_in: u64,
        rows_out: u64,
        input: &RecordBatch,
        elapsed_ns: u64,
    ) {
        let in_bytes = crate::batch_bytes(std::slice::from_ref(input));
        let bytes = if rows_in == 0 {
            0
        } else {
            (u128::from(in_bytes) * u128::from(rows_out) / u128::from(rows_in)) as u64
        };
        self.morsel_counted(op, rows_in, rows_out, bytes, elapsed_ns);
    }

    fn morsel_counted(&self, op: u32, rows_in: u64, rows_out: u64, bytes: u64, elapsed_ns: u64) {
        let c = &self.counters[op as usize];
        c.rows_in.fetch_add(rows_in, Ordering::Relaxed);
        c.rows_out.fetch_add(rows_out, Ordering::Relaxed);
        c.busy_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        CREDITED_HERE.set(CREDITED_HERE.get() + elapsed_ns);
        c.result_bytes.fetch_add(bytes, Ordering::Relaxed);
        // A pipeline operator holds one morsel at a time, so its peak *is* the largest morsel it
        // ever produced — not the sum of them, which is the whole point of streaming.
        c.peak_bytes.fetch_max(bytes, Ordering::Relaxed);
        self.mark_span(op, elapsed_ns);
    }

    /// Take `wait_ns` of the time [`Self::morsel`] credited to `op` back out of its CPU: the
    /// thread was waiting for storage. Counted as CPU, it was credit no core had earned, and the
    /// breakers of the same query then found none left for themselves ([`Self::unclaimed_cpu`])
    /// and read as unmeasured.
    pub(crate) fn waited(&self, op: u32, wait_ns: u64) {
        let c = &self.counters[op as usize];
        c.wall_ns.fetch_add(wait_ns, Ordering::Relaxed);
        c.busy_ns.fetch_sub(wait_ns, Ordering::Relaxed);
    }

    /// Credit `op`, a breaker, with the CPU its [`Clock`] read.
    fn credit(&self, op: u32, cpu_ns: u64) {
        self.counters[op as usize]
            .cpu_ns
            .fetch_add(cpu_ns, Ordering::Relaxed);
        CREDITED_HERE.set(CREDITED_HERE.get() + cpu_ns);
    }

    /// Credit `op` with one shard's part of a breaker, timed by a one-worker `clock`.
    pub(crate) fn shard(&self, op: u32, clock: &Clock) {
        self.credit(op, clock.own_cpu(self, 0));
    }

    /// Record a join's build side, once, however many morsels and workers then probe it.
    ///
    /// The table stays resident for the whole probe, so its bytes are on top of the largest
    /// morsel, and hashing it is the join's own work. `join` is the node's address
    /// (`builds::node_key`).
    pub(crate) fn built(&self, join: usize, rows: u64, bytes: u64, clock: &Clock) {
        let Some(&op) = self.ids.get(&join) else {
            return;
        };
        let cpu = clock.own_cpu(self, rows);
        let c = &self.counters[op as usize];
        c.rows_build.store(rows, Ordering::Relaxed);
        c.build_bytes.store(bytes, Ordering::Relaxed);
        c.busy_ns.fetch_add(cpu, Ordering::Relaxed);
        CREDITED_HERE.set(CREDITED_HERE.get() + cpu);
        self.mark_span(op, clock.elapsed().as_nanos() as u64);
    }

    /// Record which expression backend ran an operator.
    ///
    /// This tier reported a hardcoded `"interp"` for every operator, which was right for filter
    /// and project — they genuinely stay on the interpreter here, a measured choice documented
    /// in `stream::build_with` — and wrong for the aggregate, which compiles its computed group
    /// keys and inputs through `ops::compile_agg`. So `ds.stats()` showed `interp` on TPC-H q1,
    /// whose `sum(l_extendedprice * (1 - l_discount))` is compiled, and the one column a user
    /// profiling a query would read to see whether Tier-1 fired could never say yes.
    ///
    /// `store`, not a running combine: the tag is a property of the compiled plan, so every
    /// worker and every fold round reports the same value.
    pub(crate) fn note_backend(&self, op: u32, tag: &str) {
        self.counters[op as usize]
            .backend
            .store(backend_code(tag), Ordering::Relaxed);
    }

    /// Record a breaker: what it consumed, what it held at once, and what it produced.
    pub(crate) fn breaker(
        &self,
        op: u32,
        rows_in: u64,
        rows_build: u64,
        peak_bytes: u64,
        out: &[RecordBatch],
        clock: &Clock,
    ) {
        let rows_out = crate::count_rows(out);
        self.credit(op, clock.own_cpu(self, rows_in.max(rows_out)));
        let elapsed_ns = clock.elapsed().as_nanos() as u64;
        let c = &self.counters[op as usize];
        c.rows_in.fetch_add(rows_in, Ordering::Relaxed);
        c.rows_build.fetch_add(rows_build, Ordering::Relaxed);
        c.rows_out.fetch_add(rows_out, Ordering::Relaxed);
        c.wall_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        let bytes = crate::batch_bytes(out);
        c.result_bytes.fetch_add(bytes, Ordering::Relaxed);
        c.peak_bytes
            .fetch_max(peak_bytes.max(bytes), Ordering::Relaxed);
        self.mark_span(op, elapsed_ns);
    }

    /// The metrics document, in pre-order — the order every other executor emits.
    ///
    /// An operator that never ran (a subtree the limit short-circuited, say) is omitted rather
    /// than reported as a zero-row operator, because "did not run" and "ran and produced nothing"
    /// are different facts and the learned cardinality model must not confuse them.
    /// Fold a sub-execution's metrics into this meter, for a subtree of the metered plan that
    /// ran on another executor.
    ///
    /// A join's build side can run on the materializing executor
    /// (`builds::build_materializes_faster`), which numbers its own operators from 0 at the
    /// subtree's root. The subtree is contiguous in this meter's pre-order, so each id is offset
    /// by the root's; a metric whose kind disagrees with the node at that id is dropped rather
    /// than filed under the wrong operator. Without this every build side that took that path
    /// reported nothing: TPC-H q18's `HAVING sum(l_quantity) > 300` subquery, which keeps 57 of
    /// 1.5M orders, stayed at its default one-third estimate on every run.
    pub(crate) fn absorb(&self, root: &RelOp, sub: &ExecMetrics) {
        let Some(&base) = self.ids.get(&(root as *const RelOp as usize)) else {
            return;
        };
        for op in &sub.ops {
            self.add(base + op.op_id, op);
        }
    }

    /// [`Self::absorb`] for a sub-plan whose numbering is *not* a contiguous offset of this
    /// meter's: `map[i]` is the id, relative to `root`, of the operator the sub-plan numbers
    /// `i`, or `None` for one with no counterpart here.
    ///
    /// The chunked executor needs it for the operators above its streamed core. It runs them as
    /// a post plan in which the core's whole subtree is one `Scan` over the collected result, so
    /// every operator after that subtree in pre-order sits at a different id than in the plan
    /// this meter numbered. Those post operators — a `Sort` over a Parquet-driven aggregate, the
    /// `LIMIT` of a top-N tail — used to run unmetered and vanished from `stats()`.
    pub(crate) fn absorb_mapped(&self, root: &RelOp, map: &[Option<u32>], sub: &ExecMetrics) {
        let Some(&base) = self.ids.get(&(root as *const RelOp as usize)) else {
            return;
        };
        for op in &sub.ops {
            if let Some(Some(id)) = map.get(op.op_id as usize) {
                self.add(base + id, op);
            }
        }
    }

    /// Fold one sub-plan metric into the counter at `id`. A metric whose kind disagrees with the
    /// node at that id is dropped rather than filed under the wrong operator.
    ///
    /// Its OS counters stay behind: sub-plans can run beside each other here, and a process-wide
    /// delta taken around one of them covers the others too.
    fn add(&self, id: u32, op: &OpMetric) {
        let id = id as usize;
        let (Some(c), Some(kind)) = (self.counters.get(id), self.kinds.get(id)) else {
            return;
        };
        if *kind != op.kind {
            return;
        }
        c.rows_in.fetch_add(op.rows_in, Ordering::Relaxed);
        c.rows_build.fetch_add(op.rows_build, Ordering::Relaxed);
        c.rows_out.fetch_add(op.rows_out, Ordering::Relaxed);
        c.wall_ns.fetch_add(op.elapsed_ns, Ordering::Relaxed);
        self.credit(id as u32, op.cpu_ns);
        c.peak_bytes.fetch_max(op.peak_bytes, Ordering::Relaxed);
        c.result_bytes.fetch_max(op.result_bytes, Ordering::Relaxed);
        c.spill_bytes.fetch_add(op.spill_bytes, Ordering::Relaxed);
        if op.spilled {
            c.spilled.store(true, Ordering::Relaxed);
        }
        if backend_code(op.backend) != 0 {
            c.backend.store(backend_code(op.backend), Ordering::Relaxed);
        }
    }

    /// [`Self::finish`], with each metric's `op_id` translated through `original` (indexed by
    /// this meter's own id) — for a plan executed in a reordered form but reported against the
    /// numbering of the plan it was built from.
    pub(crate) fn finish_renumbered(self, original: &[u32]) -> ExecMetrics {
        let mut m = self.finish();
        for op in m.ops.iter_mut() {
            if let Some(&id) = original.get(op.op_id as usize) {
                op.op_id = id;
            }
        }
        for op_id in m.runtime_filtered.iter_mut() {
            if let Some(&id) = original.get(*op_id as usize) {
                *op_id = id;
            }
        }
        m.ops.sort_by_key(|op| op.op_id);
        m
    }

    pub(crate) fn finish(self) -> ExecMetrics {
        let mut m = ExecMetrics::default();
        for (id, c) in self.counters.iter().enumerate() {
            let busy_ns = c.busy_ns.load(Ordering::Relaxed);
            let elapsed_ns = busy_ns + c.wall_ns.load(Ordering::Relaxed);
            let rows_out = c.rows_out.load(Ordering::Relaxed);
            let rows_in = c.rows_in.load(Ordering::Relaxed);
            // A join whose build was hashed and never probed (a `LIMIT` was met first) did not run
            // either: reporting it would teach a cardinality of zero.
            let built = c.build_bytes.load(Ordering::Relaxed) > 0;
            if rows_in == 0 && rows_out == 0 && (built || elapsed_ns == 0) {
                continue;
            }
            if c.runtime_filtered.load(Ordering::Relaxed) {
                m.runtime_filtered.push(id as u32);
            }
            // The interval from the first worker entering this operator to the last leaving it.
            // `span_start_ns` still holding its `u64::MAX` sentinel means no unit of work was
            // ever marked, so there is no interval and `0` (unmeasured) is the honest report.
            let start = c.span_start_ns.load(Ordering::Relaxed);
            let end = c.span_end_ns.load(Ordering::Relaxed);
            let wall_span_ns = if start == u64::MAX {
                0
            } else {
                end.saturating_sub(start)
            };
            m.record(OpMetric {
                op_id: id as u32,
                kind: self.kinds[id],
                rows_in,
                rows_build: c.rows_build.load(Ordering::Relaxed),
                rows_out,
                elapsed_ns,
                wall_span_ns,
                // Transform time for a pipeline operator (a worker inside a transform is
                // running), the [`Clock`]'s reading for a breaker. It was once `elapsed_ns` for
                // both, which made a breaker's utilization `1 / threads` however many cores its
                // kernel used, and once `0`.
                cpu_ns: busy_ns + c.cpu_ns.load(Ordering::Relaxed),
                threads: self.threads,
                peak_bytes: c.peak_bytes.load(Ordering::Relaxed)
                    + c.build_bytes.load(Ordering::Relaxed),
                result_bytes: c.result_bytes.load(Ordering::Relaxed),
                spilled: c.spilled.load(Ordering::Relaxed),
                spill_bytes: c.spill_bytes.load(Ordering::Relaxed),
                peak_rss_bytes: 0,
                backend: BACKENDS[c.backend.load(Ordering::Relaxed) as usize % BACKENDS.len()],
                // Unmeasured, for the same reason `cpu_ns` is: the OS counters are
                // process-wide, and attributing them to one operator is only sound when that
                // operator owns an exclusive wall interval. In this tier operators interleave
                // across a pipeline and none does, so any per-operator split here would be a
                // fabricated number rather than an approximate one. The control plane reads
                // zeros as "unmeasured" and keeps its prior.
                hw: Default::default(),
            });
        }
        m
    }
}

/// The JSON IR `op` tag for a node — the same `snake_case` name Kyber buckets cost calibration
/// by, so a streamed operator's measurements land in the same bucket as a materialized one's.
fn kind_of(plan: &RelOp) -> &'static str {
    match plan {
        RelOp::Scan { .. } => "scan",
        RelOp::Filter { .. } => "filter",
        RelOp::Project { .. } => "project",
        RelOp::Aggregate { .. } => "aggregate",
        RelOp::Sort { .. } => "sort",
        RelOp::Limit { .. } => "limit",
        RelOp::HashJoin { .. } => "hash_join",
        RelOp::AsofJoin { .. } => "asof_join",
        RelOp::RangeJoin { .. } => "range_join",
        RelOp::Distinct { .. } => "distinct",
        RelOp::Window { .. } => "window",
        RelOp::Union { .. } => "union",
        RelOp::Unnest { .. } => "unnest",
        RelOp::Unpivot { .. } => "unpivot",
        RelOp::RowId { .. } => "row_id",
        RelOp::Sample { .. } => "sample",
    }
}

fn assign(plan: &RelOp, kinds: &mut Vec<&'static str>, ids: &mut HashMap<usize, u32>) {
    let id = kinds.len() as u32;
    kinds.push(kind_of(plan));
    ids.insert(plan as *const RelOp as usize, id);
    for c in plan.children() {
        assign(c, kinds, ids);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int64Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema};
    use bc_expr::{BinaryOp, Expr, Literal};
    use bc_ir::{ProjectionItem, RelOp};

    use super::Meter;
    use crate::par::{execute_parallel_with_metrics, ExecOptions};

    fn batch() -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from((0..100).collect::<Vec<i64>>()))],
        )
        .unwrap()
    }

    fn filtered() -> RelOp {
        RelOp::Filter {
            input: Box::new(RelOp::Scan { source_id: 0 }),
            predicate: Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Col { name: "x".into() }),
                right: Box::new(Expr::Lit {
                    value: Literal::Int(10),
                }),
            },
        }
    }

    /// A subtree run on another executor numbers its operators from 0 at its own root; folded
    /// into the whole plan's meter they must land at that subtree's ids, not at 0 and 1.
    #[test]
    fn an_absorbed_subtree_is_filed_under_its_ids_in_the_whole_plan() {
        let plan = RelOp::Project {
            input: Box::new(filtered()),
            exprs: vec![ProjectionItem {
                expr: Expr::Col { name: "x".into() },
                alias: "x".into(),
            }],
        };
        let RelOp::Project { input: sub, .. } = &plan else {
            unreachable!()
        };
        let sources = vec![vec![batch()]];
        let (_out, metrics) =
            execute_parallel_with_metrics(sub, &sources, &ExecOptions::default()).unwrap();
        let meter = Meter::new(&plan, 1);
        meter.absorb(sub, &metrics);
        let ops = meter.finish().ops;
        let filter = ops
            .iter()
            .find(|o| o.kind == "filter")
            .expect("filter metered");
        let scan = ops.iter().find(|o| o.kind == "scan").expect("scan metered");
        assert_eq!((filter.op_id, filter.rows_out), (1, 10));
        assert_eq!((scan.op_id, scan.rows_out), (2, 100));
        assert!(
            ops.iter().all(|o| o.kind != "project"),
            "the project never ran here"
        );
    }

    /// A build side that spilled on the materializing executor is reported as spilled, with its
    /// volume and backend: it is the only record that the query went to disk at all.
    #[test]
    fn an_absorbed_subtree_keeps_its_spill_and_backend() {
        let plan = filtered();
        let sources = vec![vec![batch()]];
        let (_out, mut metrics) =
            execute_parallel_with_metrics(&plan, &sources, &ExecOptions::default()).unwrap();
        for op in metrics.ops.iter_mut().filter(|o| o.kind == "filter") {
            op.spilled = true;
            op.spill_bytes = 4096;
            op.backend = "jit";
        }
        let meter = Meter::new(&plan, 1);
        meter.absorb(&plan, &metrics);
        let ops = meter.finish().ops;
        let of = |kind: &str| ops.iter().find(|o| o.kind == kind).expect("metered");
        let filter = of("filter");
        assert_eq!(
            (filter.spilled, filter.spill_bytes, filter.backend),
            (true, 4096, "jit")
        );
        assert_eq!((of("scan").spilled, of("scan").spill_bytes), (false, 0));
    }

    /// Metrics whose numbering does not line up with the meter's are dropped, never misfiled.
    #[test]
    fn a_metric_under_the_wrong_kind_is_dropped() {
        let sources = vec![vec![batch()]];
        let (_out, metrics) =
            execute_parallel_with_metrics(&filtered(), &sources, &ExecOptions::default()).unwrap();
        // A meter over a bare scan: id 0 is a scan, so the filter's metric (id 0) mismatches.
        let scan_only = RelOp::Scan { source_id: 0 };
        let meter = Meter::new(&scan_only, 1);
        meter.absorb(&scan_only, &metrics);
        let ops = meter.finish().ops;
        assert!(ops.iter().all(|o| o.kind == "scan"));
        assert!(ops.iter().all(|o| o.rows_out != 10));
    }

    /// A `LIMIT` met before a join was ever probed leaves its build hashed. That is not a join
    /// that returned nothing, and reporting it would teach the optimizer one that did.
    #[test]
    fn a_join_that_was_hashed_but_never_probed_is_not_reported() {
        let plan = filtered();
        let meter = Meter::new(&plan, 1);
        let clock = super::Clock::start(Some(&meter), 1);
        std::hint::black_box(batch());
        meter.built(&plan as *const RelOp as usize, 100, 800, &clock);
        assert!(meter.finish().ops.is_empty());
    }
}
