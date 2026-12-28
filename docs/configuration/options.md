# Configuration options

This page is the field-by-field reference for {py:class}`Config <batcher.Config>`. Each section below corresponds to one attribute of {py:class}`Config <batcher.Config>`, such as `config.execution` or `config.memory`. Defaults are the engine's tuned constants. To change a field, derive a new section with `dataclasses.replace`.

Sections appear in the order they're declared on `Config`. Within a section, the fields you're most likely to reach for come first, then the power-user thresholds.

```python
import dataclasses
from batcher import Config

base = Config()
cfg = base.replace(
    execution=dataclasses.replace(base.execution, morsel_rows=8192),
)
print(cfg.execution.morsel_rows)
# 8192
```

## execution

How work is sized and parallelized.

| Field | Default | Meaning |
|-------|---------|---------|
| `parallelism` | `0` | Worker threads. `0` means use all available cores. |
| `parallelism_sensed` | `False` | Set by Batcher, not by you: records that `parallelism` was narrowed from the driver's own host, by contention or an admission slot, rather than configured. A sensed width binds only the driver, while a configured width binds every distributed worker. |
| `morsel_rows` | `16384` | Rows per morsel (the unit of vectorized, scheduled work). Shipped to the Rust data plane. |
| `morsel_bytes` | `1048576` (1 MiB) | Byte budget per morsel. A morsel splits at whichever bound (rows or bytes) trips first, so wide/variable-width data stays memory-bounded. Shipped to the data plane. |
| `read_batch_bytes` | `16777216` (16 MiB) | Byte ceiling on one `RecordBatch` a source hands the engine. The engine re-morselizes whatever it receives, so this exists only to stop a reader that returns a whole file as one batch; it never cuts below one morsel. Lower it to bound a reader's per-batch memory, not to change the unit of work. |
| `split_bytes` | `134217728` (128 MiB) | Target byte size of one file split, so source readers never materialize a whole large file at once. |
| `cpus_per_task` | `1.0` | CPU shares requested per distributed Ray task. A heavy native op can ask for more. |
| `cpu_share_io` | `0.5` | CPU shares a CPU-light / IO-bound distributed stage (scan, filter, project, write) requests. It sits below `1.0` so such tasks pack more than one per core. This is a cold-start prior only. Once a query runs, Kyber overrides it with each operator's measured CPU utilization. Distributed path only. |
| `cpu_share_min` | `0.25` | Floor for the adaptive per-task CPU share, so an IO-bound stage never asks for an unschedulable sliver of a core. |
| `adaptive_morsel_sizing` | `True` | Shrink the per-morsel (rows, bytes) target under memory pressure so the streaming working set stays bounded. Result-invariant; the static target is used unchanged until the pressure monitor reports elevated. Set `False` to pin the static target. |
| `fuse_linear` | `True` | Fuse chains of linear streaming operators (filter/project) into one pass over the input morsels instead of a dispatch and buffer per operator. Result-invariant; engages only on a chain of two or more fusable ops. |
| `fast_path` | `False` | Skip the per-query orchestration for small in-memory plans that provably don't need it: run the optimizer (through its plan cache) and the engine, and nothing else. Result-invariant, and narrowly gated to plans that are single-node, CPU, in-memory, free of UDFs, and under a row and node cap. It keeps the cross-query learned-stats loop, so a query answered here still records what it measured, but it gives up observability: it does not appear in `explain(analyze=True)`, the event log, or the dashboard. Turn it on for a latency-sensitive serving path where the plan shape is already known good. See {doc}`/user-guide/operate/tuning/performance`. |
| `max_concurrent_queries` | `0` | Queries admitted at once; further arrivals queue. `0` is unbounded and is a true bypass, not a large limit. Above `0`, each admitted query also requests a narrower worker pool (`cores // running`), so N concurrent queries don't each ask for the whole machine. See {doc}`/user-guide/trust/hardening`. |
| `admission_queue_depth` | `1000` | Queries allowed to wait for a slot. A further arrival raises `AdmissionTimeout` rather than joining an unbounded queue, because a queue nobody drains is an outage that presents as slowness. |
| `admission_timeout_s` | `0.0` | Seconds a query waits for a slot before raising `AdmissionTimeout`. `0` waits indefinitely. |
| `query_timeout_s` | `None` | Wall-clock seconds one terminal operation, such as `collect`, a write, or `iter_batches`, may run before it is cancelled through the same path as {py:func}`bt.cancel_query <batcher.cancel_query>`. `None` is no limit. The query raises `QueryCancelledError` naming the limit and the phase it was in. `iter_batches` counts only the time spent producing batches, never the time your loop holds one. |
| `shrink_output_dtypes` | `False` | Re-narrow a pass-through output column back to its source numeric width, such as `Int32` ids widened on input, halving its footprint. It's lossless but data-dependent, so it's off by default. With it off, output types match {py:obj}`Dataset.schema <batcher.Dataset.schema>` exactly. |
| `streaming` | `True` | Run plans on the streaming executor, which pulls morsels through linear runs and materializes only at breakers, so peak memory is the breakers' state plus one morsel per worker. A breaker whose state exceeds `memory.max_memory_bytes` hands the query to the materializing executor, which spills. `False` forces that executor for every query, as a bisecting escape hatch. |
| `auto_offload_blobs` | `False` | Move a `large_binary` column out of line around a sort, so the payload crosses the breaker as a small content-addressed handle and is read back after it. The automatic form of {py:meth}`Dataset.offload_blobs <batcher.Dataset.offload_blobs>`. It pays only for genuinely large payloads, so it's off by default. |

The remaining execution fields are power-user performance thresholds. They tune how the parallel executor runs an operator, and a query produces the identical result at any setting. Each default equals the Rust constant it replaced, so leaving them untouched is bit-identical to the engine's tuned baseline. Reach for them only to tune a known hot path.

| Field | Default | Meaning |
|-------|---------|---------|
| `bloom_fp_rate` | `0.01` | False-positive rate for the hash-join probe-side bloom pre-filter. |
| `bloom_min_build_rows` | `65536` | Build-row floor above which the probe bloom pays for itself. |
| `window_parallel_row_threshold` | `32768` | Window row count above which per-partition sorts run across cores. |
| `radix_parallel_threshold` | `0` | Partial-row count above which aggregate `combine` regroups via parallel hash-radix partitioning. `0` derives it from the machine (partitions x 256), so the crossover scales with the core count; a positive value pins it. Performance only, never a different result. |
| `sort_merge_fanin` | `16` | Maximum runs merged per pass in the external (spilling) sort's k-way merge. |
| `skew_bucket_factor` | `4` | A join bucket is "hot" when it exceeds this multiple of the average bucket. |
| `skew_min_bucket_rows` | `65536` | Absolute row floor below which a join bucket is never treated as skewed. |
| `skew_min_bucket_bytes` | `4194304` (4 MiB) | Absolute byte floor below which a join bucket is never treated as skewed. |
### UDF process isolation

These fields decide what a `map_batches` UDF child process inherits from the engine. Isolation is defense in depth, not a sandbox: a UDF is arbitrary Python that can reach any syscall, so untrusted code belongs in a container.

| Field | Default | Meaning |
|-------|---------|---------|
| `udf_isolation` | `"env"` | `"none"` lets the child inherit everything. `"env"` rebuilds the child's environment from an allowlist, so it can't read `env:` secret material. `"strict"` adds the resource ceilings and the timeout below. |
| `udf_env_allowlist` | `()` | Extra environment variables a UDF child keeps, on top of the built-in allowlist of `PATH`, `HOME`, `TMPDIR`, locale, and thread and device pinning. |
| `udf_timeout_s` | `0.0` | Wall-clock seconds one UDF pool map may take. `0` is no limit. With a limit, a wedged child raises and names the UDF instead of hanging the query. |
| `udf_cpu_limit_seconds` | `0` | CPU-seconds per UDF child. `0` inherits the parent's limit. |
| `udf_memory_limit_bytes` | `0` | Address-space ceiling per UDF child. `0` inherits. Under `"strict"` a runaway allocation raises `MemoryError` in the guilty child instead of waking the kernel's OOM killer. |

## memory

Buffer-pool envelope and the out-of-core spill story. Spilling is on by default. When `max_memory_bytes` is `None`, each query senses the live memory envelope, host RAM or a container or cgroup limit, and uses that as the cap. The data plane receives a per-operator spill budget of the cap times `hard_limit`, and the Rust runtime memory pool spills any stateful operator that exceeds it rather than letting the process run out of memory. That covers aggregate, distinct, sort, join, and windowed-by-partition. Set `max_memory_bytes` to pin a cap the OS doesn't report, or set `unbounded_memory` to run fully in memory with no spilling. See the bounded-memory recipe in {doc}`profiles`.

| Field | Default | Meaning |
|-------|---------|---------|
| `soft_limit` | `0.85` | Throttle new allocations at this fraction of the envelope. Must satisfy `0 < soft_limit <= hard_limit <= 1`. |
| `hard_limit` | `0.90` | Spill to disk at this fraction; also scales the data-plane spill budget derived from `max_memory_bytes`. |
| `max_memory_bytes` | `None` | Hard memory cap in bytes. `None` senses the cap per query from host RAM or a container or cgroup limit. A value you set binds every distributed worker, while a sensed cap binds only the driver. |
| `default_total_bytes` | `8589934592` (8 GiB) | Fallback total RAM assumed when `max_memory_bytes` is unset and the OS reports no usable figure. |
| `spill_dir` | `None` | Scratch directory for spill files. `None` uses a per-query temp dir. |
| `spill_remote_uri` | `None` | fsspec URL, such as `s3://` or `gs://`, that the local spill tier overflows to, so a PB-scale spill doesn't die when local disk fills. |
| `spill_local_budget_bytes` | `None` | Local spill-tier capacity before overflowing to `spill_remote_uri`. |
| `spill_compression` | `"auto"` | Arrow-IPC codec for spilled batches, and for the disk shuffle's bucket files. `"auto"` lets the engine choose. `"lz4"`, `"zstd"`, or `None` force it. Scratch on a cluster-shared mount is compressed whatever this says, because the bytes cross a network there. |
| `spill_bucket_max_bytes` | `134217728` (128 MiB) | A spilled aggregate bucket larger than this is re-partitioned (grace recursion) so a skewed key set degrades gracefully instead of OOMing the reduce. |
| `unbounded_memory` | `False` | Opt out of the auto-sensed spill budget and keep the fully in-memory fast path, with no out-of-core spilling. Set it when you'd rather a query fail fast than spill to disk. |
| `result_cache_max_bytes` | `268435456` (256 MiB) | Memory budget for the process-wide result cache backing {py:meth}`Dataset.cache() <batcher.Dataset.cache>`, described in {doc}`/user-guide/operate/tuning/caching`. Cached Arrow results are evicted cost-aware to stay within this, so caching never grows the process without bound. |
| `result_cache_disk_max_bytes` | `4294967296` (4 GiB) | On-disk budget for the result cache's second tier. What the memory budget evicts is written here instead of dropped, so a working set larger than memory costs a read-back rather than a recompute. Scratch, not durable: it sits beside the spill files and is removed at process exit. `0` turns the tier off, making every {py:class}`StorageLevel <batcher.StorageLevel>` behave as `MEMORY_ONLY`. |
| `shared_cache_uri` | `None` | Opt-in cross-process result cache. `redis://`, `rediss://`, or `unix://` for a server shared across nodes; `rocksdb://<path>` or a bare path for an embedded database shared across runs on one node. A result is written only when every input has a durable identity and a content version, so in-memory data never shares. See {doc}`/user-guide/operate/tuning/caching`. |
| `shared_cache_ttl_seconds` | `86400` (1 day) | Expiry applied to every shared-cache write. The content version in the key already invalidates an entry when its inputs change, so this bounds staleness where that token is coarser than the data, and bounds the store's growth when nobody configured an eviction policy. `0` writes entries without an expiry. |
| `streaming_state_max_bytes` | `0` | Cap on one streaming operator's in-memory state (window partials, dedup keys, join buffers). Exceeding it raises a clear {py:exc}`ResourceError <batcher.ResourceError>` (a stalled-watermark signal) instead of OOMing. `0` derives the cap from the hard memory budget. |
| `respect_cgroup_high` | `True` | Budget against the cgroup v2 `memory.high` throttle threshold, as well as the `memory.max` kill threshold. Inert wherever `memory.high` is unset. |
| `stall_aware_pressure` | `True` | Let the kernel's memory PSI raise the pressure level, so the engine spills while reclaim is still coping. It can only raise a level, never lower one. |
| `oom_kill_backoff` | `0.8` | Fraction of the auto-sensed envelope kept when this container's `memory.events` shows it has already been OOM-killed. `1.0` disables the backoff. An explicit `max_memory_bytes` is never scaled. See {doc}`/architecture/deep-dives/memory/buffer-pool` for what these three kernel signals measure. |
| `file_cache_dir` | `None` | Local-SSD read-through cache for remote (S3, GCS, Azure) file bytes. `None` disables it. A directory caches fetched remote files there. `"auto"` picks each node's fast local disk, and resolves to no cache on a node without one. Local paths are never cached, and a miss re-fetches, so results never change. |
| `file_cache_max_bytes` | `8589934592` (8 GiB) | LRU byte budget for `file_cache_dir`. Used only when the cache is on. |
| `max_memory_bytes_sensed` | `False` | Set by Batcher, not by you: records that `max_memory_bytes` was sensed from the driver rather than configured. A sensed cap binds only the driver, while a configured cap binds every distributed worker. |

## flow_control

Credit-based backpressure for the shuffle, the Carbonite flow-control model.

| Field | Default | Meaning |
|-------|---------|---------|
| `default_credits` | `16` | In-flight batch slots when an operator has no estimate. One credit is one buffered batch. |
| `credit_ceiling_factor` | `4` | Maximum credit window is `default_credits * credit_ceiling_factor`. |
| `credit_byte_budget` | `268435456` (256 MiB) | Byte ceiling for one shuffle channel's credit window, so wide rows can't buffer GBs even within the count ceiling. |
| `shuffle_fan_in` | `8` | Maximum inbound streams a shuffle node fans in before the reduce becomes a tree of combiner stages. |
| `shuffle_fetch_fan_in` | `32` | Maximum mapper buckets a flat gather (a join, sort, or window reduce) streams at once. A flat gather holds every bucket anyway, so this caps how many peers are dialed at once rather than memory, which `credit_byte_budget` governs. |
| `gather_streams` | `48` | Concurrent Flight streams a reducer runs across all its peers, split between them. Holding this fixed is what keeps a shuffle's transfer rate independent of how finely the cluster's width cuts it into buckets. |
| `gather_inflight_bytes` | `805306368` (768 MiB) | Decoded bytes a gather may hold in flight across every stream. Divided by the stream count, it decides how many buckets one stream asks for at a time. |
| `aimd_alpha` | `1` | Additive increase: credits added per round trip. |
| `aimd_beta` | `0.5` | Multiplicative decrease applied on congestion. |
| `backpressure_high` | `0.70` | Buffer occupancy at which the producer is throttled. |
| `backpressure_low` | `0.40` | Buffer occupancy at which the producer resumes. |

These fields are the {py:class}`FlowControlConfig <batcher.FlowControlConfig>`
dataclass (the API reference lists them all). Construct one and swap it onto
`Config` to retune the shuffle:

```python
from batcher import Config, FlowControlConfig

cfg = Config().replace(flow_control=FlowControlConfig(default_credits=8))
print(cfg.flow_control.default_credits)
# 8
```

## streaming

The micro-batch loop's cadence and bookkeeping. These govern how a long-running
streaming query behaves between batches, not what it computes. The memory a streaming
operator's state may hold is `memory.streaming_state_max_bytes`, in the `memory` section.

| Field | Default | Meaning |
|-------|---------|---------|
| `idle_poll_seconds` | `0.2` | How long a runner waits before asking an idle unbounded source for data again. Only an empty pass pays it. |
| `max_window_latency_seconds` | `1.0` | Longest a `map_batches` streaming window may spend filling before it is flushed anyway. Unbounded sources only. `0` restores the size-only window. |
| `progress_history` | `100` | Micro-batch progress records a query handle keeps for `recent_progress`. |
| `watermark_idle_timeout_seconds` | `60.0` | How long a stream partition may deliver nothing before it stops holding the event-time watermark back. |
| `backpressure_enabled` | `False` | Derive each trigger's admission cap from measured throughput instead of holding it at the source's configured limit. |
| `backpressure_pid_proportional` | `1.0` | Weight on the current rate error. |
| `backpressure_pid_integral` | `0.2` | Weight on the accumulated backlog. This is the term that removes steady-state error. |
| `backpressure_pid_derivative` | `0.0` | Weight on the error's rate of change, damping overshoot on a bursty source. |
| `backpressure_min_rate` | `100.0` | Rows per second the derived rate can never fall below. |
| `backpressure_max_rows_per_trigger` | `0` | Hard ceiling on the derived cap, independent of the source. `0` is unbounded. |
| `checkpoint_delta_interval` | `10` | Changelog deltas a stateful checkpoint records before it writes a whole snapshot again. Longer chains write less and replay more on recovery. `0` disables incremental checkpointing. |

Lower `idle_poll_seconds` when first-row latency after a quiet stretch matters more than
the cost of re-listing a directory or re-asking a broker for its partitions. Raise it when
a stream is idle most of the time and the listing is expensive, such as a large cloud
prefix. The single-node and distributed runners read the same value, so an idle stream
behaves the same on one machine and on a cluster.

`max_window_latency_seconds` is the one option here that exists because a size bound and a
stream disagree. A `map_batches` pipeline only spreads across the worker pool when it is handed
several batches at once, so the streaming iterator collects source batches into a window before
applying the function. That window used to close on rows or on bytes, and both are the right
question for a file and the wrong one for a stream: a stream is bounded in rate, so "four
million rows" is a duration. At 2,000 rows a second the first output appeared after 33 minutes,
and on a 10 rows a second device topic after about four days. Nothing was hung and nothing was
leaking, so nothing said anything.

The window now closes on size or on age, whichever comes first, which is the same rule Spark's
`Trigger.ProcessingTime` and Flink's `bufferTimeout` apply for the same reason. A fast stream
still fills whole windows and keeps its throughput; a slow one emits on the interval. Only an
unbounded source is affected, so batch reads keep the pure size-based window and their existing
throughput. Raise it to trade first-row latency for larger, more efficient windows, and set it
to `0` to pin the old behavior.

The age is measured from the first batch buffered into a window and checked when a batch
arrives, never on a timer, so a source that blocks for a minute between batches flushes on its
next arrival rather than mid-read. Cutting a window early cannot change a result: `map_batches`
makes no promise about how rows are grouped into calls, and the size bounds already vary that
grouping with row width and worker count.

The `backpressure_*` options carry Spark's names and Spark's defaults, so tuning advice
written for `spark.streaming.backpressure.pid.*` applies unchanged. They are off by default,
and when on they only ever *lower* a source's configured per-trigger cap. An admission cap
changes how much of a stream a trigger reads, never what the query computes from it, so none
of them can change a result. See {doc}`Backpressure </cookbook/streaming/backpressure>`.

`watermark_idle_timeout_seconds` is a correctness dial, not a performance one. The
event-time watermark is the *minimum* over each partition's highest event time, because
that is the strongest claim a multi-partition stream can support. A minimum stalls on a
silent partition, so a partition that has delivered nothing for this long stops
contributing to it. That is a real trade: a partition idle for longer than this finds the
rows it eventually delivers ruled late. Raise it for a legitimately bursty partition; set
it to zero to disable idleness entirely and keep the conservative watermark that never
advances past a silent partition, accepting that one empty partition then holds every
window open until the state cap fires.

```python
from batcher import Config, StreamingConfig

cfg = Config().replace(streaming=StreamingConfig(idle_poll_seconds=0.05))
print(cfg.streaming.idle_poll_seconds)
# 0.05
```

## optimizer

Kyber's planning thresholds, cost model, and learned-stats behavior. This section
nests three sub-sections: `cardinality`, `cost_coeffs`, and `cost_weights`.

| Field | Default | Meaning |
|-------|---------|---------|
| `reoptimize_error` | `2.0` | Re-optimize when actual and estimated rows differ by more than a factor of `1 + reoptimize_error` (3x at the default), in either direction. |
| `target_rows_per_task` | `4000000` | Target rows per distributed task; worker fan-out tracks data size, not CPU count. |
| `fixpoint_iterations` | `8` | Maximum rewrite-phase iterations before bailing. |
| `row_bytes` | `64` | Per-row footprint used by the memory-budgeting estimate. |
| `learning_smoothing_alpha` | `0.5` | Exponential-smoothing factor toward new observations. |
| `cost_calibration_min_samples` | `20` | Minimum measured samples before a cost coefficient is calibrated from runtime. |
| `cost_calibration_clamp` | `10.0` | A calibrated coefficient stays within this factor of its default, so noise cannot produce a degenerate model. |
| `quantile_probs` | `(0.0, 0.25, 0.5, 0.75, 1.0)` | Quantile grid collected for histogram-based selectivity. |
| `build_bloom_index` | `False` | On write, build a per-column membership bloom index so a later read can data-skip an equality / `IN` predicate whose value is absent. Opt-in (~1.2 MB per million rows per column). |
| `target_bytes_per_task` | `268435456` (256 MiB) | Target bytes per distributed task; partition counts take the max of the row- and byte-derived fan-out, so a few wide rows (videos, embeddings) still shard finely enough to fit memory. |
| `broadcast_max_bytes` | `0` (auto) | Build-side byte threshold below which a join is broadcast, meaning replicated to every worker, rather than shuffled. This is the analog of Spark's `autoBroadcastJoinThreshold`, but it's sized to cache rather than to memory, because a broadcast join wins only while its one hash table stays cache-resident. `0` detects the threshold from the last-level cache. A positive value pins it. Read the effective value from `resolved_broadcast_max_bytes`. The runtime guard falls back to a shuffle if the materialized build side exceeds the threshold. |
| `locality_max_bytes` | `4194304` (4 MiB) | Shuffle volume below which co-locating a small shuffle's workers beats spreading them. A network decision, kept separate from the cache-sized `broadcast_max_bytes`. |
| `plan_cache_entries` | `256` | Optimized plans memoized in a bounded LRU, so an identical query skips re-planning. `0` disables the cache. |
| `common_subplan_max_bytes` | `268435456` (256 MiB) | Largest result held so a subplan appearing more than once in a query runs once. `0` turns the rewrite off. |
| `common_subplan_memory_fraction` | `0.0625` | Share of the hard memory budget the common-subplan budget rises to when that is larger than `common_subplan_max_bytes`, so the budget scales with the machine. `0` keeps it fixed. |
| `filter_split_materialize_cost` | `1.0` | Cost, in `cost_coeffs` work units, of the extra compacted batch paid when a cheap selective predicate is split out ahead of an expensive one. |
| `filter_split_min_gain` | `1.25` | Cost ratio a filter split must beat before it is taken, so marginal rewrites are left alone. |
| `cardinality_correction_min_samples` | `2` | Observations an operator signature needs before its learned cardinality correction is trusted. |
| `cardinality_correction_max_factor` | `32.0` | Clamp on a learned correction, to `[1/max_factor, max_factor]`. `1.0` or below disables the loop. |
| `cardinality_correction_window` | `8` | Most recent observations averaged per signature, so a correction the estimator has outgrown ages out. `0` disables the loop. |
| `learned_scalar_alpha_floor` | `0.1` | Floor on the moving-average step for learned per-signature scalars: a running mean while evidence is thin, then an average with a memory of about `1/floor` runs. |
| `ndv_sketch_max_cells` | `2147483648` | Ceiling on `rows x columns` an in-memory source may be sketched for cold-start distinct counts before planning. Only join, group, and equality columns are sketched. |
| `cardinality` | {py:class}`CardinalityConfig() <batcher.config.config.CardinalityConfig>` | Selinger-style fallback selectivities (sub-section below). |
| `cost_coeffs` | {py:class}`CostCoefficients() <batcher.config.config.CostCoefficients>` | Per-unit operator costs (sub-section below). |
| `cost_weights` | {py:class}`CostWeights() <batcher.config.config.CostWeights>` | Relative weight of CPU, IO, and network when collapsing cost to a scalar (sub-section below). |

This section is the {py:class}`OptimizerConfig <batcher.OptimizerConfig>` dataclass
(its full field list, including the three nested sub-sections, is in the API
reference). Construct one and swap it onto `Config`:

```python
from batcher import Config, OptimizerConfig

cfg = Config().replace(optimizer=OptimizerConfig(reoptimize_error=1.5))
print(cfg.optimizer.reoptimize_error)
# 1.5
```

### optimizer.cardinality

Fallback selectivities used before anything is learned, superseded by learned and
sketch-based values when present.

| Field | Default | Meaning |
|-------|---------|---------|
| `unknown_rows` | `1e12` | Row count assumed for a source of unknown size, so an unknown side is never chosen as the smaller build side. |
| `default_filter_selectivity` | `0.5` | Fraction of rows assumed to pass an unmodeled filter. |
| `eq_selectivity` | `0.1` | Selectivity of `col = literal`. |
| `range_selectivity` | `0.3333...` (1/3) | Selectivity of `col < / <= / > / >= literal`. |
| `null_selectivity` | `0.05` | Selectivity of `col IS NULL`. |
| `mcv_min_fraction` | `0.05` | A value in at least this fraction of a column's rows is kept as a most-common value, so an equality on it uses the measured frequency instead of `1/ndv`. |
| `prefix_selectivity` | `0.1` | Selectivity of a prefix or suffix match: `LIKE 'x%'`, `starts_with`, `ends_with`. |
| `substring_selectivity` | `0.05` | Selectivity of a substring or regex match: `LIKE '%x%'`, `contains`. |

### optimizer.cost_coeffs

Per-row and per-byte work units, comparable across operators.

| Field | Default | Meaning |
|-------|---------|---------|
| `scan_row` | `1.0` | Cost per scanned row. |
| `filter_row` | `0.5` | Cost per filtered row. |
| `project_row` | `0.3` | Cost per projected row. |
| `hash_build_row` | `2.0` | Cost to insert a row into a hash table. |
| `hash_probe_row` | `1.0` | Cost to probe a hash table per row. |
| `output_row` | `0.5` | Cost per emitted row. |
| `sort_row` | `1.0` | Per-row sort cost, multiplied by `log2(n)`. |
| `distinct_row` | `2.0` | Cost per row for distinct. |
| `union_row` | `0.2` | Cost per row for union. |
| `map_row` | `5.0` | Cost per row for an opaque UDF, assumed expensive. |
| `bytes_per_row` | `64.0` | Rough row width used for the IO and network axes. |
| `jit_speedup` | `4.0` | Divisor applied to an expression the Cranelift tier compiles. Calibration doesn't fit it. |

### optimizer.cost_weights

How the cost axes combine into one scalar.

| Field | Default | Meaning |
|-------|---------|---------|
| `cpu` | `1.0` | Weight of the CPU axis. |
| `io` | `1.0` | Weight of the IO axis. |
| `net` | `2.0` | Weight of the network axis; shuffle bytes hurt more than local bytes. |

## pid

Gains for the adaptive batch-size controller, a PID loop over relative latency error
that grows or shrinks the per-batch row count toward a target latency. Shipped to
the Rust data plane so the Python and Rust controllers never drift.

| Field | Default | Meaning |
|-------|---------|---------|
| `kp` | `0.4` | Proportional gain. |
| `ki` | `0.05` | Integral gain. |
| `kd` | `0.1` | Derivative gain. |
| `integral_clamp` | `5.0` | Anti-windup bound on the integral term. |
| `max_step_fraction` | `0.5` | Cap on a single step's size change (plus or minus 50%). |

These gains are the {py:class}`PIDConfig <batcher.PIDConfig>` dataclass (the full
field list is in the API reference). Construct one and swap it onto `Config`:

```python
from batcher import Config, PIDConfig

cfg = Config().replace(pid=PIDConfig(kp=0.6))
print(cfg.pid.kp)
# 0.6
```

## metadata

Where learned statistics (the MetadataHub) live and how fast confidence decays.

| Field | Default | Meaning |
|-------|---------|---------|
| `backend` | `"in_process"` | Storage backend: `"in_process"`, `"sqlite"`, `"rocksdb"`, `"redis"`, `"object_storage"`, or `"layered"`. `"sqlite"` is the durable single-node default; `"rocksdb"` is the embedded alternative for a write-heavy loop, where an LSM tree absorbs many small writes that a B-tree would pay a journal write for; `"redis"` and `"object_storage"` share statistics across a cluster, and `"layered"` caches one of those behind a local dict. |
| `uri` | `None` | Connection or path for a non-in-process backend. |
| `require_durable` | `False` | Raise a `ConfigError` when the configured backend can't be built, instead of degrading to `"in_process"` with a warning. Set it where cross-run learning is expected, so a misconfigured store fails the first query rather than silently learning nothing across runs. |

These fields are the {py:class}`MetadataConfig <batcher.MetadataConfig>` dataclass
(the full field list is in the API reference). Construct one and swap it onto
`Config`. For example, to persist learned stats across restarts:

```python
from batcher import Config, MetadataConfig

cfg = Config().replace(metadata=MetadataConfig(backend="sqlite"))
print(cfg.metadata.backend)
# sqlite
```

`"sqlite"` and `"rocksdb"` are node-local. With no `uri`, `"sqlite"` writes `$BATCHER_HOME/metadata.db`, or `~/.batcher/metadata.db`, on the machine that opened it, so two drivers on two nodes learn separately. Give `"sqlite"` a remote `uri` such as `s3://<bucket>/<prefix>/metadata.db` and it works on a local copy of that object instead: a node with no copy yet starts from the object, and the store is pushed back every five minutes while it changes and again when the process exits. A push first merges in what other nodes pushed, keeping their keys and their newer values for keys this node did not write, so a worker or a second driver cannot erase what another process learned. To share statistics between drivers that run at the same time, choose `"object_storage"` or `"redis"`, or `"layered"` in front of either, with a `uri` every driver reaches. `"rocksdb"` needs a directory `uri` and the `rocksdict` package.

On a managed cluster (Anyscale, KubeRay, or one that sets `BATCHER_RAY_CLUSTER`), and under the `"spot"` resilience profile, a still-default `"in_process"` store becomes `"sqlite"`. When `BATCHER_METADATA_URI` or `ANYSCALE_ARTIFACT_STORAGE` names a shared location, the store is a local copy of `metadata.db` under it, `batcher-metadata/metadata.db` for the artifact storage; otherwise it is the per-user file on the driver's node.

A known limitation applies to distributed `map_batches` stages. What a UDF learns inside a Ray worker, its measured per-row cost and whether it runs in threads or processes, is written to the store the worker builds from its own process's config. The driver's `config_context` doesn't reach the worker, and the driver ships it the engine's execution settings but not the `metadata` section. So unless the workers' environment selects a shared backend through `BATCHER_METADATA_BACKEND` and `BATCHER_METADATA_URI`, that learning stays in the worker's in-process store and never reaches the driver.

## governance

Whether the row filters and column masks in a {py:class}`SecurityCatalog <batcher.SecurityCatalog>` are advisory or mandatory.

| Field | Default | Meaning |
|-------|---------|---------|
| `mode` | `"off"` | `"off"`, `"advisory"`, or `"strict"`. Any other value is rejected: enforcement treats an unrecognized mode as `"advisory"`, so an unchecked typo would downgrade a strict deployment to warnings. |
| `default_deny` | `False` | **Not implemented; setting it `True` raises `ConfigError`.** No code path reads it, so a deny-by-default catalog does not exist. Restrict access with explicit grants and `mode="strict"`. |
| `audit_path` | `None` | Append every governance decision to this JSONL file. |
| `require_verified_principal` | `False` | Refuse a principal that was asserted rather than established by a verifier. |

These fields are the {py:class}`GovernanceConfig <batcher.GovernanceConfig>` dataclass.
Reach for `"advisory"` before `"strict"`: it warns instead of refusing, which is how you
find the ungoverned reads in a live workload. {doc}`/user-guide/trust/hardening` walks through
the migration.

## tenant

Which tenant a scope's work belongs to, so two workloads in one process do not share the
process-global caches and learned statistics by accident.

| Field | Default | Meaning |
|-------|---------|---------|
| `tenant_id` | `""` | Names the tenant. Empty means no tenancy: everything behaves as before. |
| `cache_share` | `0.0` | Not implemented. Any value but `0.0` raises `ConfigError`. |
| `max_concurrent_queries` | `0` | Not implemented. Any value but `0` raises `ConfigError`. Use `execution.max_concurrent_queries` for a process-wide cap. |

These fields are the {py:class}`TenantConfig <batcher.TenantConfig>` dataclass. Set them
with the {py:func}`bt.tenant <batcher.tenant>` scope, not by replacing the section:

```python
import batcher as bt

with bt.tenant("analytics"):
    print(bt.active_config().tenant.tenant_id)
# analytics
```

A tenant is a cooperating workload, not an adversary: two in one process share an address
space. See {doc}`/user-guide/trust/hardening`.

## distributed

Ray attachment, the shuffle transport, fault tolerance, restricted networks, autoscaling,
and TLS. Large enough to be its own page: see {doc}`distributed-options`.

## observability

What the engine tells you about what it did: the `batcher.*` logger hierarchy and the structured per-query event log. The event log is one JSON document per query carrying the plan, the Kyber and Carbonite decisions, and the measured per-operator profile.

| Field | Default | Meaning |
|-------|---------|---------|
| `verbosity` | `"normal"` | The one dial most users need. Takes `silent`, `quiet`, `normal`, `verbose`, `debug`, or `trace`, or the equivalent integer `0` to `5`. It sets `log_level` and `progress` together. |
| `log_level` | `None` | Explicit threshold for the `batcher.*` loggers: `CRITICAL`/`ERROR`/`WARNING`/`INFO`/`DEBUG`. `None` derives it from `verbosity`; setting it overrides only this one. Read the effective value from `resolved_log_level`. |
| `console` | `True` | Emit records to stderr. `False` for a file-only setup. |
| `log_file` | `None` | Path to a rotating log file, or `None` for no file handler. |
| `log_file_max_bytes` | `10000000` (10 MB) | Bytes per log file before it rotates. |
| `log_file_backups` | `3` | How many rotated files to keep. |
| `log_format` | `"human"` | `"human"` is a readable one-line layout; `"json"` writes one JSON object per record, for a log shipper. |
| `event_log` | `True` | Write the structured per-query event log, the analog of Spark's event log. It attaches a profile collector for the whole query, then assembles, encodes, and writes one JSON document per query. Set it to `False` when nothing reads the log and you want the control-plane overhead back. `explain(analyze=True)` and `stats()` give you the same profile on demand without it. |
| `otel_traces` | `False` | Emit an OpenTelemetry span per query, with a child span per operator, into the tracer your app already configured. It needs `opentelemetry` installed and a provider, because Batcher owns no exporter. It reuses the profile the event log already measures, so turning it on adds the emit, not the measurement. |
| `event_log_dir` | `""` | Directory for event-log documents. Empty resolves to `$BATCHER_HOME/logs` (or `~/.batcher/logs`) at write time. |
| `event_log_max_files` | `200` | Keep at most this many event-log files; the oldest are pruned on write. `0` is unbounded. |
| `progress` | `None` | Explicit progress-bar mode: `"auto"` renders only into a real TTY that has not set `NO_COLOR`/`TERM=dumb`, `"on"` forces it, `"off"` disables it. `None` derives it from `verbosity`. Read the effective value from `resolved_progress`. See {doc}`/user-guide/operate/running/observability`. |
| `ui` | `False` | Start the web dashboard automatically on the first query. It's off by default, because binding a port should be asked for. {py:func}`bt.start_ui() <batcher.start_ui>` is the explicit spelling. Use this field for a long-running service that always wants the dashboard. |
| `ui_host` | `"127.0.0.1"` | Interface the dashboard binds. Loopback by default: it exposes query text, plans, and logs, and Batcher ships no authentication. Set it to a routable address only deliberately. |
| `ui_port` | `4040` | Dashboard port. `0` asks the OS for any free port. |
| `ui_result_rows` | `0` | How many rows of each collected result the dashboard may show. They're held in memory while the process runs and never written to the event log. `0` shows none, because the dashboard has no sign-in. |
| `openlineage` | `False` | Emit an OpenLineage START and COMPLETE or FAIL event per query, carrying the column-level lineage. Events post from a bounded background queue, so a slow receiver drops events rather than adding latency. |
| `openlineage_url` | `""` | Receiver base URL. Empty reads `OPENLINEAGE_URL`. |
| `openlineage_api_key` | `""` | Bearer token. Empty reads `OPENLINEAGE_API_KEY`. Accepts an `env:`, `file:`, or `cmd:` secret reference. |
| `openlineage_namespace` | `"batcher"` | Namespace jobs and datasets are recorded under, conventionally one per environment. |
| `openlineage_timeout_s` | `5.0` | Per-request timeout for the lineage POST. It bounds the drain thread, never a query. |
| `query_label` | `""` | A name for the queries run under this config, such as `"nightly-orders-etl"`. Every query in scope carries it on its `QUERY_START` event, in the `query_label` column of {py:func}`bt.query_history() <batcher.query_history>`, on a write's `WriteManifest.query_label`, and as a note on the exception when it fails. Empty is no label. |

These fields are the
{py:class}`ObservabilityConfig <batcher.config.config.ObservabilityConfig>` dataclass. Construct
one and swap it onto `Config`. For example, to ship JSON logs and see every decision the engine makes:

```python
from batcher import Config
from batcher.config import ObservabilityConfig

cfg = Config().replace(observability=ObservabilityConfig(log_level="INFO", log_format="json"))
print((cfg.observability.resolved_log_level, cfg.observability.event_log))
# ('INFO', True)
```

Every field takes a `BATCHER_OBSERVABILITY_*` environment override, so a deployment can raise the log level or turn the event log off with `BATCHER_OBSERVABILITY_EVENT_LOG=0` without touching code.

## Inspecting and editing

`Config()` is the defaults. To read the config a query would actually run under, call `active_config()`. It resolves to the innermost of the layered sources: the config file, the `BATCHER_*` environment variables, {py:func}`set_config <batcher.set_config>`, and any enclosing {py:func}`config_context <batcher.config_context>` block. That makes it what you check when a tunable doesn't seem to be taking effect.

```python
from batcher.config import Config, ExecutionConfig, active_config, config_context

print(active_config().execution.morsel_rows)
# 16384

with config_context(Config().replace(execution=ExecutionConfig(morsel_rows=4096))):
    print(active_config().execution.morsel_rows)
    # 4096

print(active_config().execution.morsel_rows)
# 16384
```

The returned `Config` is frozen, like every section: derive a new one rather than trying
to mutate it.

Read any field through its section, and derive a new config to change one.

```python
import dataclasses
from batcher import Config

base = Config()
print(base.optimizer.cardinality.eq_selectivity)
# 0.1

cfg = base.replace(
    optimizer=dataclasses.replace(
        base.optimizer,
        cardinality=dataclasses.replace(base.optimizer.cardinality, eq_selectivity=0.05),
    )
)
print(cfg.optimizer.cardinality.eq_selectivity)
# 0.05
```

## Requirements and limitations

Batcher validates a config where you install it, not where it's used. Invalid values raise {py:exc}`ConfigError <batcher.ConfigError>` at the config entry point, meaning `set_config`, `config_context`, `from_env`, or `from_file`, rather than failing confusingly at runtime. That covers a negative retry count, a `soft_limit` above `hard_limit`, and a non-positive timeout. A half-configured TLS block fails the same way.

`Config` and every section are frozen. Derive a new one with {py:meth}`Config.replace <batcher.Config.replace>` or `dataclasses.replace` rather than assigning to a field.

`execution.query_timeout_s` is cooperative. The engine stops at its next morsel or operator boundary, a `map_batches` stage stops before its next batch, an out-of-core operator stops before its next input chunk or spilled bucket, and `iter_batches` checks as each batch arrives, so a query overruns the limit by up to one such step. A distributed query's Ray tasks are not interrupted by it.

The worker fan-out is a terminal-call parameter, {py:meth}`ds.collect(num_workers=...) <batcher.Dataset.collect>`, not a `Config` field. The `distributed` section tunes how the fan-out behaves once chosen, not how wide it is.

Every field of every section except `distributed`, `accelerator`, and `fault_tolerance` is listed here. Those three have pages of their own. {py:obj}`batcher.config.describe_options() <batcher.config.describe_options>` returns the live list with current values.

## See also

- {doc}`environment` for the `BATCHER_*` variables and the JSON file format.
- {doc}`profiles` for worked configurations built from these fields.
- {doc}`../architecture/fault-tolerance` for what the `distributed` retry and recovery fields protect against.
