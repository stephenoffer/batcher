# Observability

Batcher reports what it is doing through one channel. Every subsystem publishes to a single
internal event bus, including the Kyber optimizer, the Carbonite resource manager, the Core
executor, and the distributed scheduler. Everything you can *see* is a consumer of that
bus:

| Surface | What it is for | Default |
| --- | --- | --- |
| {doc}`Terminal progress bar <terminal>` | watching a query run, interactively | on in a real terminal |
| Structured logs | what the engine decided, and why | `WARNING` and above |
| Web dashboard | pipelines, runs, plans, warnings and logs, searchable | off ({py:func}`bt.start_ui() <batcher.start_ui>`) |
| JSON event log | the durable per-query artifact, on disk | on |

Because they share one source, they don't measure differently. The timeline in the dashboard and the
profile in the on-disk event log are the same measurements, under the same query id.

A shared source isn't a delivery guarantee, though. The bus is best-effort by contract: a sink that raises is skipped, and one that keeps raising is detached, after which it sees nothing more. A surface can also miss events simply because it was attached late. When two views disagree, one of them missed events. The measurement itself is the same.

The event log takes one step more than the live surfaces. The per-query profile is assembled once, when the query finishes. Batcher publishes it onto the bus, which is how the dashboard gets it, and writes the same document to the event log. OpenTelemetry spans, when you turn them on, come from that same profile:

![While a query runs, Kyber, Carbonite, Core, the distributed scheduler and the engine's log records all publish to one event bus, which carries a single query id. Three surfaces subscribe to it: the terminal progress bar for the live phase, the web dashboard started by bt.start_ui() for runs, plans and logs, and the process-wide metrics counters for throughput and durations. When the query ends, one measured query profile holding the plans, decisions and per-operator measurements is published back onto the bus as stages, written as the same document to the JSON event log on disk, which is on by default, and emitted from the same profile as OpenTelemetry spans when otel_traces is on. Because the profile is measured once, the dashboard and the event log can't disagree.](/_static/diagrams/observability_bus.svg)

## Verbosity, the one dial

Nearly everything above is reachable through a single setting. `verbosity` is the
`-v`/`-vv` ladder every CLI has, spelled out:

| Level | Name | Shows | Rust tracing |
| --- | --- | --- | --- |
| 0 | `silent` | nothing but unrecoverable failures | off |
| 1 | `quiet` | errors only, and no progress bar | `error` |
| 2 | `normal` | **default**: warnings + progress bar | `warn` |
| 3 | `verbose` | + optimizer and resource decisions | `info` |
| 4 | `debug` | + per-phase timings and plan detail | `debug` |
| 5 | `trace` | + Rust per-morsel spans; progress bar forced on | `trace` |

```python
import batcher as bt
from batcher.config import ObservabilityConfig, active_config, set_config

set_config(active_config().replace(observability=ObservabilityConfig(verbosity="debug")))
```

Names and integers are interchangeable, so a CLI counting `-v` flags can pass the number
straight through:

```python
ObservabilityConfig(verbosity=4)  # same as "debug"
```

Or from the environment, without touching code:

```bash
BATCHER_OBSERVABILITY_VERBOSITY=trace python job.py
```

`trace` is the only level where the two ladders differ. Python's `logging` has no level
below `DEBUG`. The engine's Rust `tracing` spans do, and that is where per-morsel work is
visible, so `trace` means `DEBUG` in Python and `TRACE` in Rust.

### Overriding one component

`log_level` and `progress` are the two knobs `verbosity` sets. Each defaults to `None`,
meaning "derive me". Set either explicitly to override that one alone:

```python
# Chatty logs, but never draw a progress bar, such as inside a TUI you own.
ObservabilityConfig(verbosity="debug", progress="off")

# A progress bar, but keep the log stream quiet.
ObservabilityConfig(verbosity="normal", log_level="ERROR")
```

Read the effective values back with `resolved_log_level` and `resolved_progress`.
`log_level` itself is `None` whenever you are driving with the dial.

```{admonition} Why `None` and not a default string
:class: note

With a concrete default there is no way to distinguish "the user asked for `WARNING`" from
"nobody said anything", so a preset could never know whether it was allowed to act. `None`
makes the precedence unambiguous, which is why it is the default rather than `"WARNING"`.
```

## The terminal

In an interactive terminal a query renders a live status line naming the phase it is in, and
collapses to one aligned summary when it finishes. {doc}`The terminal <terminal>` covers
what each field means, how the display degrades on a terminal that cannot draw it, and when
it suppresses itself.

## Logs

All engine logs live under the `batcher.*` logger hierarchy, one logger per subsystem, such
as `batcher.kyber`, `batcher.carbonite`, and `batcher.core`. Batcher owns that hierarchy and
nothing else, so your application's own `logging` setup keeps working untouched.

For the common cases there are one-line switches. `set_log_level` takes a level name, a
`logging` constant, or a verbosity preset, and applies immediately rather than at the next
query. `enable_logging` turns the console handler on, optionally writing a rotating file as
well, and `disable_logging` silences the console without disturbing your own configuration.

```python
from batcher.config import disable_logging, enable_logging, set_log_level

set_log_level("debug")
enable_logging("info", log_file="/tmp/batcher.log")
disable_logging()
```

`set_verbosity` moves the whole ladder, log level and progress bar together, and
`set_progress` controls the bar alone. Reach for `get_logger` when you want to attach a
handler or set a level on one subsystem with plain stdlib calls:

```python
from batcher.config import get_logger, set_progress, set_verbosity

set_verbosity("verbose")
set_progress(False)
print(get_logger("kyber").name)
# batcher.kyber
```

For anything these don't cover, one config controls all of them:

```python
set_config(
    active_config().replace(
        observability=ObservabilityConfig(
            log_level="INFO",  # CRITICAL | ERROR | WARNING | INFO | DEBUG
            log_format="json",  # "human" (default) or "json" for a log shipper
            log_file="/var/log/batcher.log",
            console=False,  # file-only
        )
    )
)
```

Engine log records carry structured fields, not only a sentence. The terminal layout is
[logfmt](https://brandur.org/logfmt), the `key=value` convention from Heroku and the Go
ecosystem, behind a fixed-width prefix. One line is therefore both aligned for a human and
parseable by a log processor without a bespoke regex per message. Values are quoted only when
they contain a space, as the convention requires. Field *names* follow the OpenTelemetry
practice of carrying their unit, so the field is `duration_ms` rather than `duration` and a
number's meaning never depends on surrounding prose.

```text
14:19:25  INFO     kyber        join reorder  tables=3 cost=1.25 note="two words" query_id=20240502-141925-000003
```

```json
{"time": "2024-05-02T14:19:25.412Z", "level": "INFO", "logger": "batcher.kyber",
 "message": "join reorder", "query_id": "20240502-141925-000003", "pid": 41207,
 "thread": "MainThread", "fields": {"tables": 3, "cost": 1.25}}
```

Four fields are attached for you rather than by the call site:

`query_id` names the query in flight. It is read from the ambient scope when the record is
formatted rather than passed in, so a plain `logger.warning` deep inside a subsystem is
correlated too. It is the same id the event log document, the plan DAG, and the dashboard
row use, which is what makes a log line joinable to the plan and the
profile that describe the same run.

`time` is RFC 3339 in UTC. Log platforms reject a local-time, comma-separated stamp and
fall back to ingest time, which silently reorders a stream whose whole value is its order.

`pid` and `thread` are what make a distributed stream readable: the same subsystem logs
from the driver and from every worker into one index.

An exception is carried as `exc_type` and `exc_message` alongside the formatted traceback,
so you can alert on a class of failure instead of matching a regex against a sentence.

The `log_level` also drives the Rust data plane's tracing, so raising it to `DEBUG` reveals
the engine's per-operator work, not only the Python control plane's.

`DEBUG` additionally reveals records from the decoder libraries the engine links, such as
the audio decoder behind `.audio.decode()`. Below `DEBUG` those stay hidden, and that is
deliberate rather than an oversight. A decoder reports a payload it cannot parse as an
error, but every media expression treats an unreadable payload as a null row, because an
unstructured corpus is expected to be mixed. Forwarding those reports would put one error
line in your log per row that is behaving exactly as documented, and would bury the
engine's real diagnostics underneath them.

The suppression is also what keeps the null path fast. Each forwarded record acquires the
Python GIL, which serializes the parallel decode. Turn `DEBUG` on when you are diagnosing
why a specific file will not decode, and expect a mixed corpus to run slower while it is on.

## The web dashboard

Start it and keep working. It runs on its own port, in a daemon thread, and never blocks
the process it is observing:

```python
import batcher as bt

bt.start_ui()  # returns 'http://127.0.0.1:4040'
bt.start_ui(port=8080, open_browser=True)
```

It opens on **Home**, which answers whether anything needs attention: pipelines whose last run failed or raised a warning, what is running, the ones you starred, and the most recent runs. The rest of the menu is for finding something specific:

| Page | What it is for |
| --- | --- |
| **Pipelines** | Every pipeline, with its last run, how often it fails, and its usual time |
| **Runs** | Every run, with a chart of when each one ran and how long it took |
| **Warnings** | What Batcher noticed, grouped by kind, with the pipelines each one affects |
| **Logs** | The engine's log lines, searchable and filtered by level |
| **Streams** | Continuous queries: whether each keeps up, its throughput, and the state it holds. Shown once a stream has run |
| **Learning** | What the optimizer has learned: how good its row estimates are, what it knows about each table and column, which strategies won, and every entry it has stored |
| **System** | The machine, the CPU and memory this process uses, every setting, the cluster's workers, and what each thread is doing |

Press `Ctrl+K`, or `Cmd+K` on a Mac, on any page to search everything at once: pipeline names, tables, columns, tags, run ids, and error text. Press `?` for the other keys and for a definition of each term.

### What a pipeline is

A *pipeline* is every run of one plan shape. Its identity is the *plan signature*, the fingerprint Kyber keys learned statistics on, so the pipeline you see and the thing the optimizer learned about are the same. Two runs over different data share a pipeline. A structurally different query starts another.

A pipeline is named after what it reads and does until you give it a name. You can also star it, tag it, write a note on it, and mute a warning you've already looked into. All of that is written to `$BATCHER_HOME/pipelines.json`, which defaults to `~/.batcher/pipelines.json`, so it survives a restart, and a pipeline stays listed after its runs have been cleared away.

### Find a run or a pipeline

The search box above each list takes plain words, `field:value` filters, or both. Put `-` in front of a filter to leave those rows out. The box suggests the fields and their values as you type.

| Search | What it finds |
| --- | --- |
| `orders status:failed` | Failed runs that mention orders |
| `duration:>10s spill:>0` | Runs over ten seconds that spilled to disk |
| `warning:slower` | Runs well above their pipeline's usual time |
| `column:revenue -tag:finance` | Pipelines that return a revenue column and aren't tagged finance |

Every column sorts, and you can choose which columns appear. The address of the page holds the search, the sort order, and the time range, so a link shows somebody else the same list. Save a search you use often as a view, or export the rows as CSV.

The lists are filtered and sorted in the process that serves the dashboard, and the browser receives one page of rows at a time. The dashboard keeps a summary of the newest 20,000 runs.

### Inspect one run

A run opens on a summary: how long it took against the runs before it, a timeline of its phases, the steps that cost the most, the SQL it was written as, what needs attention, and what the optimizer, the resource manager, and the scheduler decided. The other tabs hold the detail:

- **Plan** draws the steps as a graph, lists them in a table, or prints them as text you can copy. Select a step to see what it does, its rows, its CPU time, and how far off the row estimate was. Switch from **As run** to **As written** to see the plan before the optimizer changed it. The graph follows the data from its sources to the result. Rest the pointer on a step to trace what it depends on and what depends on it, or select **Walk through** to go through the steps one at a time.
- **Result** lists the columns the run returned, and where a write landed.
- **Log** holds the lines logged while the run was going.
- **Details** has the run's id, its inputs, the time each phase took, what it used of the machine, and a link to the full record as JSON.

A run that failed shows its error first, with the place in your code that raised it. Any two runs can be compared step by step.

**Save to file** writes a run's full record as JSON, and **Open a saved run** on the Runs page shows one that somebody sent you. A file you open stays in your browser and isn't added to the history. The record holds the plan, including the literal values in it, and the SQL. Before it records SQL, Batcher takes credentials out of URLs, and hides every quoted value of a statement that mentions a password, a token, or the like. Check a file before you send it.

### Watch and cancel a running query

While a run is going, its page shows the phase it's in and how long it has taken against its usual time, or how many partitions have finished on a cluster. The steps appear when it finishes, because the engine reports them all at once.

Select **Cancel run** twice to stop it, which does what {py:func}`bt.cancel_query <batcher.cancel_query>` does. The query stops at its next batch of rows and raises `QueryCancelledError` where it was called. A cancelled run is listed as cancelled and isn't counted as a failure.

Cancelling works only on a dashboard bound to loopback, and only for queries of the process that serves it. The dashboard has no sign-in, so one bound to a wider address refuses. A query read with `iter_batches` has no button, because it ends when you stop reading it.

Rows of the result are left out by default, because the dashboard has no sign-in and rows are the data itself. To keep the first few rows of each collected result while the process runs, set `ui_result_rows`. They're never written to disk:

```python
from batcher.config import set_option

set_option("observability.ui_result_rows", 20)
```

### See what the optimizer has learned

Batcher measures every step it runs and plans later queries with what it saw. The **Learning** page shows that knowledge:

- **Row estimates** compares what the optimizer expected with what each step produced, and shows the correction it applies next time.
- **Tables and columns** lists each table's size and the statistics known about its columns.
- **Strategies** shows the time each join strategy took, and whether planning a query once or in stages was faster.
- **Costs** shows how fast each kind of step runs on this machine, and what the optimizer charges for it.
- **Everything stored** lists every entry behind the other tabs.

Some statistics are values from your data, such as a column's smallest and most common ones. The page says that they're known but leaves them out unless `ui_result_rows` is set.

By default this knowledge ends with the process. To keep it, set `metadata.backend` to `sqlite`.

### Runs from before the dashboard started

The dashboard also reads the {ref}`event log <json-event-log>`, so it lists runs that finished before it started and runs of other processes that write to the same directory. Those have their plan, timings, and error. They don't have log lines or result rows, which are only held in memory. How far back it goes depends on `event_log_max_files`, which keeps the newest 200 runs unless you raise it.

```{note}
The dashboard shows what was measured. A step the engine didn't time shows no time rather than zero, and the timeline shows phases rather than steps, because the engine records how long a step took, not when it began.
```

{py:func}`start_ui <batcher.start_ui>` is idempotent. Calling it again returns the URL of the dashboard already
running rather than binding a second port. Ask for that URL at any time with {py:func}`bt.ui_url() <batcher.ui_url>`,
which returns `None` when no dashboard is running. That helps when a helper needs to print
or link the dashboard without caring who started it:

```python
if bt.ui_url() is None:
    bt.start_ui()
print(f"dashboard: {bt.ui_url()}")
```

Passing `port=0` asks the OS for any free port, which is the right choice in tests and in
any environment where 4040 may already be taken. Read back the actual port from the
returned URL or from {py:obj}`bt.ui_url() <batcher.ui_url>`.

Stop it when you are done, or let the process exit and it is cleaned up automatically:

```python
bt.stop_ui()
```

To have a long-running service always expose it, turn it on in config instead of calling
`start_ui` by hand:

```python
set_config(active_config().replace(observability=ObservabilityConfig(ui=True, ui_port=4040)))
```

```{admonition} The dashboard binds to loopback on purpose
:class: warning

It exposes plans, table and column names, error messages, and log lines, which are effectively facts about your data.
The default `ui_host="127.0.0.1"` is reachable only from the machine running the engine.
Setting it to `0.0.0.0` publishes all of that to your network. Do it deliberately, behind
whatever authentication your environment provides. Batcher ships no authentication of its
own.
```

(json-event-log)=
## The JSON event log

Independently of the live surfaces, every query writes one structured JSON document to
`$BATCHER_HOME/logs`, which defaults to `~/.batcher/logs`. The document holds the logical
and optimized plan, the decisions, and the measured per-operator profile. This is the
durable artifact, and it is where the dashboard finds runs from before it started. A run that
raised is recorded too, with its plan, its error message, and the file and line it came from.

```python
set_config(
    active_config().replace(
        observability=ObservabilityConfig(
            event_log=True,  # on by default
            event_log_dir="/data/batcher-events",
            event_log_max_files=1000,  # oldest pruned on write; 0 = unbounded
        )
    )
)
```

`event_log=False` removes the per-query write. That is worth doing when you run many small
queries and nothing consumes the documents. Otherwise leave it on.

### Query the history as a table

{py:func}`bt.query_history() <batcher.query_history>` reads those documents back as a `Dataset`, one row per completed query, with the measurements rather than the plan: `total_elapsed_ms`, `rows_produced`, `spilled`, `bytes_spilled`, `peak_memory_bytes`, the CPU usage, and a `profile_path` naming the full document. The questions an operator asks of a run history are relational, such as which queries spilled or which ran longer than a second, so the answer is a filter rather than a script over a folder of JSON:

```python
import dataclasses
import tempfile

import batcher as bt
from batcher.config import active_config, config_context

log_dir = tempfile.mkdtemp()
cfg = active_config().replace(
    observability=dataclasses.replace(
        active_config().observability, event_log=True, event_log_dir=log_dir
    )
)
with config_context(cfg):
    ds = bt.from_pydict({"k": ["a", "b", "a"], "v": [1, 2, 3]})
    ds.group_by("k").agg(s=bt.col("v").sum()).collect()

history = bt.query_history(log_dir)
print(history.select("rows_produced", "spilled").to_pydict())
# {'rows_produced': [2], 'spilled': [False]}
slow = history.filter(bt.col("total_elapsed_ms") > 1000.0)
```

With no argument it reads the directory `event_log_dir` names, the same one the engine writes. Only completed queries are included, so that a duration or a row count always describes a whole run. Find a query that raised in the dashboard, in its own document in the event log, in the trace, or as an OpenLineage `FAIL` event.

## Metrics

Everything above is built for one query at a time. A scrape loop wants a handful of numbers
forever instead, and the same bus feeds process-wide counters for that: throughput, the
duration histogram, per-operator work, data-quality contracts, and what the run cost the
machine in CPU, memory, and disk. See {doc}`Metrics <metrics>`.

## OpenTelemetry

If your organization already collects traces, emit into them rather than standing up a
second place to look. Batcher emits one span per query with a child span per operator, into
the tracer your application configured. It owns no exporter:

```python
set_config(active_config().replace(observability=ObservabilityConfig(otel_traces=True)))
```

This needs the `otel` extra, `pip install 'batcher-engine[otel]'`, plus a provider the host
app sets up. It reuses the same measured profile as the event log, so turning it on adds the
span emit and nothing else. The measurement was already happening.

The spans carry real timestamps. Emission happens after the query has finished, so the
query span is placed over the interval the query actually occupied and each operator span
is given its measured duration. A waterfall therefore ranks the operators by length, the
same ranking the `OP SHARE` column shows in
{doc}`explain(analyze=True) </user-guide/operate/tuning/explain-plans>`.

One thing is deliberately *not* reconstructed: where each operator sat inside that interval.
The profile records a duration per operator and no start offset, so every operator span
begins at the query's start. Laying them out end to end would look more like a waterfall and
would be an invention. On the streaming executor, where operators genuinely interleave, it
would be a wrong one.

A query that raises produces a span too, with the exception recorded on it and the span
status set to `ERROR`. Without it the one class of run you most want to find in a trace
backend would be the only class that was never there, and a latency histogram built from
these spans would silently exclude every timeout.

| Attribute | On | Meaning |
| --- | --- | --- |
| `batcher.query_id` | query | the id shared with the event log, the dashboard, and every log record from the run |
| `batcher.rows`, `batcher.total_ms` | query | what the query returned and how long it took |
| `batcher.bottleneck.kind`, `.op_id` | query | the dominant operator, so a backend can group by it |
| `batcher.cores_busy`, `batcher.cpu_ms`, `batcher.peak_rss_bytes` | query | what the run cost the machine; filter on `batcher.cores_busy < 2` to find queries that failed to parallelize |
| `batcher.ok` | query | `false` on a failed query; absent on a successful one |
| `batcher.op.kind`, `.rows_in`, `.rows_out`, `.elapsed_ms` | operator | the same per-operator facts `explain(analyze=True)` prints |
| `batcher.op.spill_bytes` | operator | present only when the operator spilled, because a 1 GiB spill and a 100 GiB one are the same boolean |
| `batcher.op.scope` | operator | `driver` or `worker`, distinguishing the driver tree from the distributed map sub-plan |

## OpenLineage

Column-level lineage leaves the process the same way. Set `openlineage=True` and Batcher posts
one OpenLineage run event per query, a `START` before execution and a `COMPLETE` or `FAIL`
after, carrying the column-level lineage the governance layer already computes:

```python
# docs: skip
set_config(
    active_config().replace(
        observability=ObservabilityConfig(openlineage=True, openlineage_url="http://marquez:5000")
    )
)
```

An empty `openlineage_url` reads the standard `OPENLINEAGE_URL` variable, and an empty
`openlineage_api_key` reads `OPENLINEAGE_API_KEY`. Events are posted from a bounded background
queue, so a slow receiver costs a dropped event rather than query latency.
{doc}`/integrations/observability/lineage` covers the receiver side.

## Requirements and limitations

Every surface on this page reports from the process that ran the query, which on a cluster is the driver. That has three consequences for a deployment with more than one driver:

- **The event log and `query_history()` are per driver.** The driver writes each document to its own `event_log_dir`, and `query_history()` reads that directory on the machine it runs on. Two drivers on two nodes keep two histories. Point `event_log_dir` at a mount every driver shares to read one history across them.
- **Learned statistics follow the `metadata` backend.** The `sqlite` backend's default file is `$BATCHER_HOME/metadata.db`, or `~/.batcher/metadata.db`, on the node that opened it, so each node learns alone. Given a remote `uri`, `sqlite` keeps a local copy of one object there, which a new node starts from and each process pushes back to. A push merges in what the others pushed rather than replacing it, so the next driver sees what all of them learned. Drivers running at the same time share only through `object_storage` or `redis`, or `layered` in front of either, pointed at a location every driver reaches. See {doc}`/configuration/options`.
- **Learning recorded inside a Ray worker stays in that worker.** A distributed `map_batches` stage runs in Ray workers, and the UDF sizing it learns there, such as a function's measured per-row cost and whether it runs in threads or processes, is written to the worker's own metadata store. The worker builds that store from its own process's config, because the driver's `config_context` doesn't cross the process boundary and the driver ships the engine's execution settings, not the `metadata` section. Unless the workers' own environment selects a shared backend through the `BATCHER_METADATA_*` variables, that is the default `in_process` store, so the learning never reaches the driver and is lost when the worker process exits.

A write is reported as one query, covering both running the plan and storing its result.

A distributed query's CPU figure is what Batcher's tasks, actors, and shuffle workers used. It leaves out the following:

- **The driver.** Planning and scheduling run in your own process, where Batcher can't tell its CPU from the rest of your program's.
- **Worker start-up.** The time a Ray worker process takes to start and to import Batcher isn't counted, so a query that starts many workers costs the cluster more than it reports.
- **Failed work.** A task that fails and is retried reports only the attempt that succeeded.
- **Sharing one actor pool between concurrent queries.** Actors keep one account each. When two queries use the same warm pool at once, the first to finish is charged for both.
- **Continuous streaming queries.** Their workers' CPU isn't collected.

## See also

- {doc}`Explain plans </user-guide/operate/tuning/explain-plans>`: reading a plan before you run it.
- {doc}`Performance </user-guide/operate/tuning/performance>`: turning what you saw here into a faster query.
- {doc}`Troubleshooting </user-guide/operate/running/troubleshooting>`: symptom-first debugging.
- {doc}`The terminal <terminal>` and {doc}`Metrics <metrics>`: the live line and the process-wide counters in depth.
- {doc}`/cookbook/operations/observability`: verbosity, logging, and execution statistics, as a script.
