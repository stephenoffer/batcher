# Configuration recipes

This page collects worked {py:class}`Config <batcher.Config>` recipes for common deployment goals.

Batcher has no built-in named profiles and no `apply_profile`. A profile here is a `Config` object you build for a goal and activate with {py:func}`set_config <batcher.set_config>` or {py:func}`config_context <batcher.config_context>`. Each recipe derives from `Config()` with `dataclasses.replace` on the sections it changes. Every other field stays at its tuned default.

```python
import dataclasses
import batcher as bt
from batcher import Config, set_config, config_context
```

## Low-latency small queries

For many small, interactive queries the priority is low fixed overhead. `execution.fast_path` skips the per-query orchestration for small in-memory plans that provably don't need it, and still records learned statistics. It gives up observability: those queries don't appear in `explain(analyze=True)`, the event log, or the dashboard. `parallelism=0` keeps every core available.

```python
base = Config()
low_latency = base.replace(
    execution=dataclasses.replace(base.execution, parallelism=0, fast_path=True),
)

with config_context(low_latency):
    out = bt.from_pydict({"x": [1, 2, 3, 4]}).filter(bt.col("x") > 2).to_pydict()

print(out)
# {'x': [3, 4]}
```

## Large, spill-heavy jobs

For jobs whose intermediate state exceeds memory, spill earlier and cap the budget
to the container limit so the OS does not over-commit. A larger morsel amortizes
per-batch overhead across more rows.

```python
base = Config()
large_job = base.replace(
    execution=dataclasses.replace(base.execution, morsel_rows=65536),
    memory=dataclasses.replace(
        base.memory,
        soft_limit=0.70,
        hard_limit=0.80,
        max_memory_bytes=16 * (1 << 30),  # 16 GiB cap
    ),
)

set_config(large_job)
```

## Constrained-memory container

When running inside a container whose limit the OS does not report, set
`max_memory_bytes` explicitly so spill decisions use the real ceiling.

```python
base = Config()
container = base.replace(
    memory=dataclasses.replace(base.memory, max_memory_bytes=4 * (1 << 30)),
)
print(container.memory.max_memory_bytes)
# 4294967296
```

## Re-optimize sooner

To re-optimize more readily when estimates miss, lower `reoptimize_error`. The adaptive loop re-plans when the measured row count and the estimate differ by more than a factor of `1 + reoptimize_error`, in either direction.

```python
base = Config()
aggressive = base.replace(
    optimizer=dataclasses.replace(base.optimizer, reoptimize_error=1.5),
)
print(aggressive.optimizer.reoptimize_error)
# 1.5
```

## Bounded memory: spill instead of crash

To make a single-node job survive an input far larger than memory, set
`max_memory_bytes`. That bounds the engine and opts it into out-of-core
spilling: the Rust runtime memory pool spills stateful operators that exceed the
budget rather than letting the process get OOM-killed. Point `spill_dir` at fast
local scratch (NVMe), and optionally overflow to object storage at PB scale.

```python
base = Config()
oom_resilient = base.replace(
    memory=dataclasses.replace(
        base.memory,
        max_memory_bytes=8 * (1 << 30),  # 8 GiB cap, so the spill budget is 8 GiB * hard_limit
        spill_dir="/mnt/nvme/batcher-spill",
        spill_remote_uri="s3://my-bucket/spill/",  # overflow when local disk fills
    ),
)

with config_context(oom_resilient):
    # A high-cardinality aggregate that would not fit in 8 GiB spills and still
    # returns the correct result.
    out = bt.from_pydict({"k": [1, 2, 1, 3], "v": [10, 20, 30, 40]})
    out = out.group_by("k").agg(s=bt.col("v").sum()).to_pydict()

print(sorted(zip(out["k"], out["s"])))
# [(1, 40), (2, 20), (3, 40)]
```

## Fault-tolerant cluster

For a long distributed job on a cluster where nodes may be lost, raise the Ray retry
budgets and the shuffle recompute attempts, and turn on keepalive so a dropped
connection is detected quickly. Speculation backs up stragglers.

```python
base = Config()
resilient_cluster = base.replace(
    distributed=dataclasses.replace(
        base.distributed,
        task_max_retries=4,  # rerun a transiently-failed shuffle task
        actor_max_restarts=2,  # respawn a crashed compute actor
        recovery_max_attempts=5,  # more recompute-and-retry rounds for a flaky cluster
        flight_idle_timeout_s=120.0,  # tolerate longer GC pauses before declaring death
        flight_keepalive_s=10.0,  # detect a dropped connection within ~10 s
        speculation_max_backups=2,  # back up the slowest stragglers
    ),
)

print(resilient_cluster.distributed.task_max_retries)
# 4
```

## Time-limited allocation

On a batch scheduler your job is killed when its allocation ends, with no reclamation
notice to poll. Batcher reads `SLURM_JOB_END_TIME` on its own. Every other scheduler
publishes a wall-clock *limit* rather than an end time, so export the lease as
`BATCHER_DEADLINE_SECONDS`, or the exact moment as `BATCHER_DEADLINE_EPOCH_S` in Unix epoch
seconds. Any one of them makes the job preemptible, which selects the `"spot"` profile
automatically.

`drain_lead_s` is the only knob worth tuning: it's how long before the deadline each
worker stops taking new work and migrates its shuffle output to a survivor. Raise it when
partitions are large enough that a migration takes longer than the two-minute default.

```python
base = Config()
leased = base.replace(
    distributed=dataclasses.replace(
        base.distributed,
        resilience="spot",  # implied by a detected deadline; explicit here
        drain_lead_s=300.0,  # start migrating 5 min before the allocation ends
    ),
)

print(leased.distributed.drain_lead_s)
# 300.0
```

Submit the job with an early warning as well, so a lost clock or a shortened allocation
still gets a signal:

```bash
sbatch --signal=B:USR1@300 --time=04:00:00 run_batcher.sh
```

## Tuning the autoscale wait

Out of the box the engine already fills the cluster. It cuts each node into several workers, gives each an even share of that node's cores, and scales the reducer count with the fan-out. On an autoscaling cluster it also waits, with a bound, for autoscaler-launched nodes before sizing the fan-out, so a big query runs on the grown cluster. That wait auto-enables when Batcher detects an autoscaling cluster, meaning Anyscale, a spot node, or `BATCHER_AUTOSCALE=1`. The recipe below only tunes it. Set `autoscale_wait_s=0` to opt out on a fixed cluster, or raise it when nodes boot slowly.

```python
base = Config()
saturating = base.replace(
    distributed=dataclasses.replace(
        base.distributed,
        autoscale_wait_s=300.0,  # wait up to 5 min for a slow-booting node pool
        autoscale_poll_s=5.0,  # check capacity every 5 s
        autoscale_stall_s=120.0,  # give up 2 min after capacity stops growing
    ),
)

print(saturating.distributed.autoscale_wait_s)
# 300.0
```

To pin the fan-out instead and skip the wait entirely, pass `num_workers=` to the terminal call, such as {py:meth}`ds.collect(num_workers=16) <batcher.Dataset.collect>`. That's a call parameter, not a `Config` field.

## Reusing a recipe

A recipe is an ordinary `Config`. Define it once, then activate it for the current thread with
`set_config` or per block with `config_context`. `Config` is immutable, so the same object
is safe to reuse and to combine by chaining `replace` calls. See {doc}`options` for every
field you can change.

## See also

- {doc}`index`: the runtime entry points, `set_config` and `config_context`.
- {doc}`options`: every configurable field, with its default and its unit.
- {doc}`environment`: the same settings as `BATCHER_*` variables, and the precedence order
  when both are present.
- {doc}`/user-guide/operate/tuning/performance`: which of these knobs actually moves a slow query, and
  in what order to try them.
- {doc}`/integrations/compute/ray`: attaching to a cluster, and what the `distributed.*` fields
  above control once you are on one.
