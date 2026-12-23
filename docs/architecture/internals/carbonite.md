# Carbonite

Carbonite is Batcher's resource manager. It decides whether a plan is feasible, hands out memory reservations and shuffle credits, and decides when a query must spill. It does nothing else: rewriting a plan is Kyber's job and computing a result is the engine's. Most users never call it directly. It runs underneath every query and keeps the engine inside its memory envelope, so a query too large for memory slows down rather than dying.

Carbonite sits in the contract loop between the optimizer and the executor:

![The Kyber-Carbonite-Core feedback loop: Kyber decides (plan + estimated cost), Carbonite protects (allocations), Core executes, and measured cardinalities and peak memory flow back to Kyber.](/_static/diagrams/carbonite_loop.svg)

Kyber decides what to run and what it should cost. Carbonite decides whether that
fits, and protects against OOM and cascading failure. Core runs the plan and
reports what actually happened, which Kyber learns from on the next run.

## What it does

The `ResourceManager` is a thin orchestrator over four pluggable policies
(admission, spill, flow control, and memory estimation) plus the memory subsystem:
a buffer pool and a pressure monitor. Its job comes down to four decisions.
`validate(plan)` answers whether a plan is feasible. When it does not fit, the
verdict carries a counter-offer for Kyber to re-plan around, such as a smaller credit
window or a lower parallelism, rather than a flat rejection. `reserve(bytes)` accounts an
allocation against the process-wide buffer pool and reports whether it fit, without waiting,
so concurrent queries cannot collectively overshoot the envelope. A query whose reservation
is denied goes out-of-core, and one with no out-of-core path is refused before its sources
are read, unless its estimate rests on a guess. The refusal names what the plan needed, the
operator that binds it and the statistics it was sized from, and the budget with how much of it
other work held. `should_spill(plan)`
compares a plan's estimated footprint against live memory, sending a query that will
not fit out-of-core instead of letting it die. And `grant_credits(requested)` hands a
shuffle channel its credit window, clamped so no single channel can starve the rest.

## Memory and spill

Carbonite manages one memory envelope and keeps the engine inside it. Allocations
throttle at the soft limit and the engine begins spilling to disk at the hard
limit. Aggregation, join and sort all have a spill path, so the failure mode of a
too-large query is slower, not dead.

| Knob (`config.memory`) | Default | Meaning |
|------------------------|---------|---------|
| `soft_limit` | `0.85` | Throttle new allocations at this fraction of the envelope. |
| `hard_limit` | `0.90` | Begin spilling to disk at this fraction. |
| `max_memory_bytes` | `None` | Cap in bytes. `None` is sensed at each terminal from host RAM, honoring a container or cgroup limit, and frozen for the query. |
| `unbounded_memory` | `False` | Opt out of the sensed spill budget and stay fully in memory, for a query that should fail fast rather than spill. |

Set `max_memory_bytes` explicitly when the real ceiling is one the OS won't report. A sensed cap describes the driver and binds only the driver, while a cap you set binds every distributed worker too.

### Why a query went out of core

Two independent signals route a query to the spilling executor, and they call for
opposite responses. An estimate over budget is about the plan and is answered by
reshaping it; live memory pressure is about the box and is answered by finding what else
holds memory. `explain(analyze=True)` names which one fired:

```python
# docs: run
import batcher as bt

ds = bt.from_pydict({"k": [1, 2, 1, 2], "v": [10, 20, 30, 40]})
report = ds.group_by("k").agg(total=bt.col("v").sum()).explain(analyze=True)
print("[carbonite/resources]" in report)
```

```text
True
```

The report carries two Carbonite decisions. The admission decision names the operator
that binds the constraint, not just which resource ran out, so an infeasible plan points
at the join or aggregate to reshape. The resource decision, recorded after execution,
carries the envelope's peak utilization, the result cache's hit rate, and the pressure
level the query actually ran under, because the same plan is fast with headroom and slow
at the edge of the budget.

### Disk is governed too

Spilling trades memory pressure for disk pressure, and a full scratch volume is a hard
failure rather than a slow one: an out-of-space write cannot be retried or degraded. The
local tier is therefore classified on its own three-level ladder, measured rather than
accounted, so a volume filled by a co-tenant is seen as readily as one this query filled:

| Level | Meaning |
|-------|---------|
| `NORMAL` | Ample room; buckets stay on the fast local tier. |
| `ELEVATED` | Under a quarter free; new buckets route to `spill_remote_uri` if one is set. |
| `FULL` | Under the reserve floor; the local tier is exhausted. |

New buckets route away at `ELEVATED` rather than waiting for `FULL`, because a bucket's
tier is fixed when it opens: by the time the floor is crossed, several buckets can already
be streaming to a volume that cannot hold them. Set `memory.spill_remote_uri` to give them
somewhere to go. Without it the local tier is all there is, and a full disk fails the
query with a message naming the volume and the fix.

Which volume that is has one answer, `_internal.site.scratch.spill_scratch_dir`: the configured
`memory.spill_dir`, else the best measured node-local volume, else the system tempdir. Every
layer that asks reads it, which matters because a second copy fails quietly. The hardware
fingerprint that keys every learned spill threshold once described a container's overlay
while the spill itself landed on the node's NVMe, merging two machine classes that behave
nothing alike.

The reading reaches the query profile alongside the memory figures, under the Carbonite
resource decision's `scratch_disk` key: the resolved path, the measured pressure level, and
free and total bytes. A probe that could not be taken reports `UNKNOWN` and `-1` rather than
`NORMAL` and `0`, because "I could not measure this" and "this volume is empty" are
different answers and only one of them is good news.

### Concurrent queries divide the envelope

The envelope is one process-wide figure, so a query that plans against all of it while
others run has planned against memory it does not have. `execution.max_concurrent_queries`
makes the division real. A query admitted while N are running compares its estimated peak
against `1/N` of the envelope, which is Spark's `ExecutionMemoryPool` rule at query
granularity. The concurrency limiter already divided the *cores* this way; the
memory half is what stopped sixteen concurrent queries all reading as "fits" and all taking
the in-memory path.

The buffer pool keeps the whole envelope. The share bounds what a query *plans* to hold
rather than what the process may hold, because shrinking the pool would make a concurrent
query's already-granted reservation retroactively unaffordable. A nested `collect()` inside a
`map_batches` UDF takes no admission slot, so it cannot halve the budget of the query that
is already paying for the machine. The default is unbounded concurrency, where the share is
exactly 1 and nothing changes.

`explain(analyze=True)` reports the share and the live occupancy beside the budgets, under
the Carbonite resource decision's `memory_share` and `admission` keys.

## Streaming is governed too

A streaming query is a long-lived consumer of the same envelope, and it reaches Carbonite
the same way a batch query does: through the config it is started under.

`start_streaming_query` senses `memory.max_memory_bytes` from the live envelope, honoring a
cgroup limit, and pins it for the query. That figure is what the data plane's spill backstop
and every streaming operator's state cap derive from. Without it a streaming query ran on
the static 8 GiB fallback, a cap a 4 GiB container never reaches before the kernel kills
it, and one that forces a 512 GiB host out of core a decade early.

The micro-batch loop runs on its own thread, and a thread does not inherit context
variables. So the loop takes a *snapshot* of the launching context, which both carries the
sensed envelope across the thread boundary and gives it the right lifetime: a streaming
query outlives the `config_context` block that started it, so its configuration is frozen at
launch rather than read live. The snapshot applies to every streaming query, single-node or
distributed, because both run on the same engine.

Two limits worth knowing. The sensing does not yet reach the distributed launchers:
`start_distributed_stream` and `start_distributed_stream_drain` are not wrapped, so a
distributed streaming query still runs under whatever `max_memory_bytes` the caller set.
Set it explicitly for a distributed stream until they are.

And the streaming state cap is **per operator**, not per query. Each stateful streaming
operator compares its retained state against the whole budget independently, so a pipeline
with a windowed aggregate, a dedup, and a stream-stream join can hold three times the
envelope with every check passing. Narrow the group keys, or set
`memory.streaming_state_max_bytes` to a fraction of the envelope, when a query has more than
one stateful operator.

## Flow control

The shuffle uses credit-based backpressure: one credit is one in-flight
`RecordBatch` slot, so a channel's credit window is a direct bound on its memory. A
producer blocks when its credits reach zero. Carbonite is the authority that grants
the window and clamps any per-operator request to `default_credits *
credit_ceiling_factor`.

| Knob (`config.flow_control`) | Default | Meaning |
|------------------------------|---------|---------|
| `default_credits` | `16` | In-flight batch slots when an operator has no estimate. |
| `credit_ceiling_factor` | `4` | Maximum window is `default_credits` times this factor. |
| `shuffle_fan_in` | `8` | Inbound streams a shuffle node fans in before the reduce becomes a tree of combiners. |
| `aimd_alpha` / `aimd_beta` | `1` / `0.5` | Additive increase per round trip; multiplicative decrease on congestion. |
| `backpressure_high` / `backpressure_low` | `0.70` / `0.40` | Buffer occupancy that throttles, then resumes, the producer. |

`default_credits` is the window a channel opens with. `config.distributed.adaptive_credits`
then governs what happens to it, and it is on by default: a TCP-like AIMD controller grows
and shrinks the window per remote fetch from observed backpressure, so the shuffle backs off
under memory pressure instead of holding a fixed window. Set it to `False` to pin the static
grant. Either way the merged output is the same, because a credit window bounds in-flight
batches and nothing else.

## Data transfer

On a cluster, bulk batches move over Arrow Flight (`bc-transport`), not through the
Ray object store. Which transport runs is one knob:

| `config.distributed.transport` | Behavior |
|--------------------------------|----------|
| `"auto"` (default) | Flight on a genuine multi-node cluster; Arrow-IPC disk files on one node or a shared filesystem. |
| `"flight"` | Force network shuffle. |
| `"disk"` | Force the disk shuffle (only safe when every worker shares a filesystem at the same path). |

The disk shuffle's working directory is driver-local, so `"auto"` will not pick it
across nodes unless you also set `config.distributed.shared_filesystem`.

### Published shuffle output is memory too

A shuffle bucket is the one large footprint the buffer pool used to miss. Nobody reserves
it. A mapper produces the bucket, hands it to the node's Flight store, and it stays
resident until a reducer collects it, so with as many mappers as reducers a node holds its
whole share of the shuffle in memory no reservation covers.

The store now takes a reservation equal to what it holds, against the same envelope every
operator draws on. When the pool cannot cover a growth, the store writes its largest
buckets to local disk and reads them back on fetch. The rows are unchanged, so the cost is
a re-read and nothing else, and a shuffle that fits the envelope never touches the disk.

That reservation also makes published output the first thing the pool asks to spill when
another operator cannot get memory. It is the right first victim: a published bucket is
finished work waiting to be collected, so spilling it stalls nobody, where spilling a
half-built hash table interrupts an operator that is still using it.

### Same-node zero-copy fast path

Within a shuffle, a reducer's sources fall into three tiers, and Carbonite picks the cheapest for each one with no configuration:

| Source | Path | Cost |
|--------|------|------|
| Same process | `DIRECT_MEMORY`, reading straight from the local store | No copy and no socket |
| Same node, different process | `SHARED_MEMORY`, mmapping a 64-byte-aligned Arrow IPC file, decoded zero-copy | About a memcpy |
| Another node | `NETWORK`, over credit-bounded Arrow Flight | One gRPC stream |

The common GPU-cluster shape packs several worker actors per node, so many of a
reducer's fetches are same-node-but-cross-process, which is exactly the tier the
shared-memory path accelerates. It is on by default (`config.distributed.shared_memory_transfer`),
and three properties make it safe to leave on.

It limits itself. The mmap file is a second copy (in tmpfs, so RAM) on top of the in-memory
store Flight serves remote reducers from, so a mapper skips the mirror whenever the node is
under memory pressure (`PressureLevel.SPILL`+) and the reducer falls back to Flight. On a
churning spot node, where recompute transiently doubles live state, the fast path steps
aside rather than risking OOM.

It preserves concurrency. Same-node buckets are read from shared memory inside the
concurrent gather, so cross-node buckets still fan out in parallel while the same-node
fraction skips the socket.

It preserves the result. A shm miss, whether the bucket was not mirrored or sits on another
node or shared memory is unavailable, falls back to Flight transparently, and the bytes are
identical either way.

### Cross-node throughput scales with the cluster

A single reducer's inbound rate is bounded by its NIC. The scaling is in the aggregate all-to-all, where every node reduces at once, so total shuffle throughput grows with the node count. It can, because the mergeable `partial`, `combine` and `finalize` algebra plus credit flow control keep per-node memory bounded however wide the cluster is. The shuffle runtime's worker-thread pool is sized to the host's cores, clamped to keep concurrent decode near the NIC's rate without oversubscribing nodes that pack many actors. Override it with the `BATCHER_SHUFFLE_RT_THREADS` environment variable only for an unusual node shape.

## Self-tuning from measured metadata

The contract loop does more than protect the current query. It *learns* from it.
Core measures what every operator actually did, its rows in and out, wall time, per-core CPU
busy fraction and peak bytes, and records it into the `MetadataHub`. Carbonite then
sizes the next run against that measured reality instead of a cold plan estimate.
Every decision here is result-invariant: it changes how much memory a query
reserves, when it spills, and how big a morsel is, never what the query returns.
That invariance is property-tested, a tuned run against an untuned one, which is what lets
the sizing learn aggressively. The worst a stale learned value can do is cost
throughput.

### The learned memory model

Carbonite's headline learner is the `LearnedMemoryModel`. It closes a specific gap:
Core records each operator's *actual* peak memory (`m_peak_bytes`), but historically
every sizing decision (admission, spill, reservation, morsel) sized from Kyber's
plan estimate alone and never consulted what the operator really used. The model is
the memory analog of Kyber's cost calibration: from the measured peaks it fits a
per-operator-family bytes-per-input-row figure. That is a ratio rather than an absolute peak,
so a 1M-row aggregate and a 10-row one share one coefficient. Each sizing decision blends
the plan's byte estimate toward the measured figure, clamped so a noisy sample can't move
sizing far.

That single blended peak feeds every memory decision through one `estimated_bytes(plan)`:
`should_spill` routes a query out-of-core when its *measured* footprint won't fit,
`recommend_spill_partitions` shards the spilled state so each bucket stays bounded,
`recommend_spill_compression` compresses a large IO-bound state, and admission and
`reserve` account against reality. Morsel sizing tightens too: the widest learned
per-row width caps the morsel row count so a workload of wide rows (large strings,
embeddings, blob handles) keeps its true byte working set within budget. On a cold
store the model is an empty pass-through: every method defers to the plan estimate,
so a first run is byte-for-byte the pre-learning behavior.

The ratio only means something against the width the plan actually sized with, which Kyber
publishes as `PlanProperties.row_size`. Rescaling against the flat `optimizer.row_bytes`
default instead is wrong by `row_size / row_bytes`, which is one to two orders of magnitude
on exactly the wide payloads the byte-true width exists to model. Measured: a 410 MB aggregate
over 4 KiB rows read as 26 GB, so every envelope decision took the spill branch the moment
that family was learned, and the learner made the plan worse the more it knew.

### Learned flow control

The credit machinery learns the same way. `grant_credits(requested, signature=...)` warm-starts a
recurring shuffle channel from the window past runs of that shape converged on (a
learned credit window), rather than the static `default_credits`. The AIMD controller
still governs the window actually used from live backpressure, with hysteresis
between `backpressure_high` and `backpressure_low` so a channel does not oscillate.
Learning therefore moves only the *starting point*. A distributed run learns it from where
its receivers' rounds moved the window, weighted by the bytes each delivered, and never from
the grant the driver holds, which is not a measurement. Single-node-equals-distributed equivalence is
untouched, because a credit window only bounds in-flight batches, never the result.

### The sibling tuning layers

Carbonite owns the memory and resource half of a larger, coherent self-tuning system;
the other halves live in their own subsystems and are wired together by `api`:

- **Kyber, in `learned_tuning`**, picks *physical strategy* from measured runs: a UCB1
  bandit over equivalent join algorithms (hash / broadcast / sort-merge), learned
  broadcast-byte and sort-merge-row thresholds (an OLS line crossover), learned
  build-side and partition priors, and whether partial pre-aggregation pays off. See
  {doc}`/architecture/internals/kyber`.
- **`dist/adaptive_sizing`** tunes distributed scheduling: learned
  UDF/inference actor-pool size, GPU batch caps, source partition count, per-task CPU
  share, shuffle reducer fan-out, and straggler-speculation aggressiveness. Each one is
  a pure scheduling knob under the mergeable algebra.
- **`api/tuning`** is the conductor half. It *activates* the read-side decisions
  each subsystem exposes and *records* the measured outcomes back, closing every
  feedback loop (join bandit, group-reduction, the shuffle window its receivers moved to) so the
  learning actually accrues. See the adaptive re-optimization loop in
  {doc}`/architecture/internals/execution`.

All of them share the one rule above: they tune performance and scheduling, and a
cold `MetadataHub` reproduces the untuned behavior exactly.

## Tuning

Carbonite reads its knobs from {py:class}`Config <batcher.Config>`. Derive a new config to change one:

```python
import dataclasses
from batcher import Config

base = Config()
cfg = base.replace(
    memory=dataclasses.replace(base.memory, hard_limit=0.95),
    flow_control=dataclasses.replace(base.flow_control, default_credits=8),
)
```

See {doc}`/configuration/options` for every field.

## See also

- {doc}`/architecture/internals/kyber`: the optimizer whose plans Carbonite checks feasibility for.
- {doc}`/architecture/internals/execution`: where reservations and spill actually happen.
- {doc}`/configuration/options`: every memory and flow-control knob named on this page.
- {doc}`/architecture/deep-dives/memory/buffer-pool`: how the envelope is accounted, one allocation at a time.
- {doc}`/architecture/deep-dives/distribution/credit-flow-control`: the credit protocol in full detail.
