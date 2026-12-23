# Troubleshooting

The errors below are the ones you are most likely to hit. Nearly all of them come
from the same few causes: a column that does not exist, a string passed where an
expression belongs, or a method that lives somewhere other than where you remembered
it.

## Start from the symptom

If your problem is not an exception message, find the row that matches what you are seeing
and follow it. The rest of this page covers the exceptions themselves.

The six symptoms people hit most often each have a usual cause and a first move, shown here before the full table:

![A decision tree that starts from what you see and branches into six symptoms, each with its usual cause and what to do. Nothing ran, or a Dataset repr came back: a Dataset is lazy and no terminal operation was called, so call collect(). ColumnNotFoundError: a typo, or an earlier step dropped or renamed the column, so check .columns. PlanError on filter(): a string was passed where an expression belongs, so use bt.col() or ds.sql(). Correct but slow: a filter didn't push, the build side is the wrong way round, or an estimate missed, so read the plan with explain-plans. Recomputes each time: a Dataset is a plan and every terminal runs it again, so cache() it. Out of memory: state is held in memory and spilling is off by default, so pass spill=True and read about spilling.](/_static/diagrams/troubleshooting_tree.svg)

| Symptom | Read this |
|---|---|
| Nothing ran, or the result is a {py:class}`Dataset <batcher.Dataset>` repr | "Nothing happened when I called a transformation", below |
| The answer is wrong | {doc}`/user-guide/operate/tuning/explain-plans`, then {doc}`/user-guide/trust/data-quality` to assert what you expected |
| Correct, but too slow | {doc}`/user-guide/operate/tuning/performance`, then {doc}`/getting-started/tutorials/foundations/optimizing-a-slow-query` |
| A query is taking far too long and you want it to stop | "Stopping a query that is taking too long", below |
| Out of memory | "A large query runs out of memory", below, and {doc}`/architecture/deep-dives/memory/spilling` |
| The same query keeps recomputing | {doc}`/user-guide/operate/tuning/caching` |
| A file will not read, or the schema disagrees across files | {doc}`/user-guide/moving-data/reading-data` and {doc}`/user-guide/transform/columns/type-system` |
| Credentials or an object-store path fail | {doc}`/user-guide/moving-data/cloud-storage` and {doc}`/user-guide/trust/secrets` |
| A write failed, or two writers collided | {doc}`/user-guide/moving-data/writing-data` and {doc}`/user-guide/moving-data/lakehouse` |
| A distributed run hangs, or a worker died | {doc}`/architecture/fault-tolerance` and {doc}`/integrations/compute/ray` |
| A worker cannot import a module your UDF uses | "Check what remote workers need", below |
| You want to know what the engine actually did | {doc}`/user-guide/operate/running/observability` |

```python
import batcher as bt

ds = bt.from_pydict({"x": [1, 2, 3], "y": [10, 20, 30]})
```

## Nothing happened when I called a transformation

A Dataset is lazy. Transformations build a plan and return a new Dataset without doing
any work. If you expected output, call a terminal operation.

```python
filtered = ds.filter(bt.col("x") > 1)  # builds a plan, runs nothing
print(filtered.to_pydict())  # this executes
# {'x': [2, 3], 'y': [20, 30]}
```

Terminal operations are `collect`, `to_pydict`, `to_pylist`, `count`,
`iter_batches`, `show`, and the write methods.

## Unknown column

Referencing a column that is not in the input raises {py:exc}`ColumnNotFoundError <batcher.ColumnNotFoundError>`, a
subclass of {py:exc}`PlanError <batcher.PlanError>`, with the available names. Check for typos and confirm earlier
steps did not drop or rename the column.

```python
try:
    ds.select("nope").to_pydict()
except Exception as exc:
    print(type(exc).__name__, "-", exc)
# ColumnNotFoundError - projection 'nope' references unknown column(s) ['nope'] Available columns: 'x', 'y'
```

`.columns` shows the current schema names at any point in the chain.

```python
print(ds.with_columns(z=bt.col("x") + bt.col("y")).columns)
# ['x', 'y', 'z']
```

## filter needs an expression, not a string

`filter` takes an {py:class}`Expr <batcher.plan.expr_ir.core.Expr>`. A raw string is not a predicate; build the condition with
{py:obj}`bt.col <batcher.col>`.

```python
try:
    ds.filter("x > 1")
except Exception as exc:
    print(type(exc).__name__, "-", exc)
# PlanError - filter() requires an expression, e.g. col('x') > 0; got str. A SQL string goes to ds.sql(...) instead, ...

ok = ds.filter(bt.col("x") > 1)
print(ok.to_pydict())
# {'x': [2, 3], 'y': [20, 30]}
```

To filter with SQL syntax instead, use {py:meth}`ds.sql <batcher.Dataset.sql>` or {py:obj}`bt.sql <batcher.sql>`.

## The keyword to `agg` is the output name

A positional aggregate is *self-naming*: it keeps the source column's name. Pass a keyword
when you want to choose the output name, which is usually what you want, because the
self-named column shadows the input it was computed from.

```python
selfnamed = ds.group_by("x").agg(bt.col("y").sum())
print(selfnamed.sort("x").to_pydict())
# {'x': [1, 2, 3], 'y': [10, 20, 30]}

named = ds.group_by("x").agg(total=bt.col("y").sum())
print(named.sort("x").to_pydict())
# {'x': [1, 2, 3], 'total': [10, 20, 30]}
```

There is no {py:meth}`.alias() <batcher.plan.expr_ir.core.Expr.alias>` on an aggregate. The keyword is the output name.

## Boolean operators need parentheses

`&`, `|`, and `~` bind tighter than comparison, so combine compared expressions
with explicit parentheses on each side.

```python
ok = ds.filter((bt.col("x") > 1) & (bt.col("y") < 30))
print(ok.to_pydict())
# {'x': [2], 'y': [20]}
```

Writing `bt.col("x") > 1 & bt.col("y") < 30` parses as `bt.col("x") > (1 &
bt.col("y")) < 30` and will not do what you want.

## I cannot find a method I expected

The surface is deliberately small, and a few operations sit somewhere other than where
you might reach first:

- {py:meth}`collect() <batcher.Dataset.collect>` returns a pyarrow Table. To get a pandas DataFrame, call {py:meth}`.to_pandas() <batcher.Dataset.to_pandas>` on
  that Table, not on the Dataset.
- `distinct()` and `unique()` are the same operator under two names, so use whichever
  spelling your background makes natural.
- {py:meth}`ds.sql(query) <batcher.Dataset.sql>` binds the current dataset as the table `self`. The top-level
  {py:obj}`bt.sql <batcher.sql>` is what you want when a query names more than one table.
- {py:meth}`ds.cast <batcher.Dataset.cast>`, {py:meth}`ds.fill_null <batcher.Dataset.fill_null>`, and {py:meth}`ds.drop_nulls <batcher.Dataset.drop_nulls>` work over whole columns. When you want
  the same thing on one derived value, the expression methods do it:
  {py:meth}`ds.with_columns(x=bt.col("x").cast("float64")) <batcher.Dataset.with_columns>`.

```python
table = ds.collect()
print(type(table).__module__, type(table).__name__)
# pyarrow.lib Table
```

## Catching errors by type

Every Batcher failure subclasses {py:exc}`bt.BatcherError <batcher.BatcherError>`, so one `except bt.BatcherError`
catches them all without importing anything internal. A near miss on a real column names the one you meant, whichever verb you typed it into:

```python
try:
    ds.filter(bt.col("yy") > 1).to_pydict()
except bt.ColumnNotFoundError as exc:
    print(exc)
# filter references unknown column(s) ['yy'] Did you mean 'y'? Available columns: 'x', 'y'
```

The available columns are truncated rather than listed in full, so a miss against a
400-column table does not bury the error under the schema it is complaining about. When you
want the whole list, it is on the exception as `.available`, along with `.column`,
`.suggestion` and `.hint`, which is what a script should read. The rendered sentence is for
people and may be reworded. The fields are the contract.

Catch a narrower type when you want to react differently. The catchable types are all
reachable as `bt.<Name>`:

| Type | Catch it for | Also a |
|------|--------------|--------|
| {py:exc}`bt.PlanError <batcher.PlanError>` | an invalid plan or schema, raised eagerly at build time | `ValueError` |
| {py:exc}`bt.ColumnNotFoundError <batcher.ColumnNotFoundError>` | a reference to a column that isn't there (carries `.column`) | `PlanError`, `ValueError`, `KeyError` |
| {py:exc}`bt.ConfigError <batcher.ConfigError>` | an out-of-range or inconsistent configuration value | `ValueError` |
| {py:exc}`bt.MissingDependencyError <batcher.MissingDependencyError>` | an optional extra that isn't installed (carries `.install`) | `RuntimeError`, `ImportError` |
| {py:exc}`bt.AccessDeniedError <batcher.AccessDeniedError>` | a governed table or column the principal can't read | `PermissionError`, `OSError` |
| {py:exc}`bt.ExecutionError <batcher.ExecutionError>` | an operator failing at runtime in the engine | `RuntimeError` |
| {py:exc}`bt.OptimizationError <batcher.OptimizationError>` | the optimizer failing to produce a physical plan | |
| {py:exc}`bt.CompileError <batcher.CompileError>` | JIT compilation failing (the interpreter still runs) | `RuntimeError` |
| {py:exc}`bt.ResourceError <batcher.ResourceError>` | the resource manager unable to grant memory or credit | |
| {py:exc}`bt.IOError <batcher.IOError>` | a source or sink failing to read, write, list, or open | |
| {py:exc}`bt.FormatError <batcher.FormatError>` | an unknown format, or a file malformed for its format | |
| {py:exc}`bt.CommitError <batcher.CommitError>` | an atomic write commit failing (a concurrent-writer conflict) | |
| {py:exc}`bt.SchemaError <batcher.SchemaError>` | schemas that can't be reconciled across files or against an expected one | |
| {py:exc}`bt.DataQualityError <batcher.DataQualityError>` | a `ds.dq...fail()` expectation with violating rows, or a `join`/`update` `validate=` cardinality check (carries the counts) | `ValueError` |
| {py:exc}`bt.BackendError <batcher.BackendError>` | a specific execution backend failing | `RuntimeError` |
| {py:exc}`bt.TransportError <batcher.TransportError>` | the distributed data plane (shared memory / Flight) failing | |

Because several also subclass a builtin, existing `except ValueError` and
`except ImportError` handlers keep working unchanged.

## Stopping a query that is taking too long

Ctrl-C during a long `collect()` stops it, even though the engine releases the interpreter
lock while it runs and Python would otherwise have no chance to deliver the signal until the
query finished.

Cancellation is *cooperative*. The engine checks between morsels, between operators, and
between the merge passes of a spilling sort, so a query stops at the next such point rather
than instantly. A query part-way through building a join's hash table stops when that build
completes. A cancelled query never returns a partial result, because rows that look
complete and are not are worse than an error.

What it raises depends on who cancelled it. Ctrl-C comes back as `KeyboardInterrupt`, which
is what pressing it is supposed to produce. A cancel from another thread raises
`QueryCancelledError` instead, a subclass of {py:exc}`bt.ExecutionError <batcher.ExecutionError>`, because nobody
pressed anything. A second Ctrl-C reaches
Python's previous handler, so the usual hard interrupt still escapes a query that will not
stop.

To stop a query from somewhere other than the keyboard, such as another thread or a notebook
cell, list what is running and cancel by id:

```python
import batcher as bt

print(bt.running_queries())
# []
```

Each terminal operation registers one id for its duration, so
{py:func}`running_queries() <batcher.running_queries>` is empty between queries. From a
second thread, {py:func}`bt.cancel_query(query_id) <batcher.cancel_query>` asks that one to
stop and returns whether it was still running:

```python
import batcher as bt

print(bt.cancel_query("q-already-finished"))
# False
```

`False` means the query had already finished. That isn't an error, because a cancel racing a
completion has no correct loser.

A cancelled query stops at its next boundary: a morsel or an operator in the engine, the next
batch of a `map_batches` stage, the next input chunk or spilled bucket of an out-of-core
operator. It gives back what it held on the way out: its memory reservations, its admission
slot and its spill files, and a cancelled `write.parquet` to one file leaves none behind.
[`tests/integration/test_cancel_releases_capacity.py`](https://github.com/stephenoffer/batcher/blob/main/tests/integration/test_cancel_releases_capacity.py)
cancels each of those phases and checks each of those.

```{note}
This covers a query running in *this* process. On a distributed run the driver cancels its
own execution and the Ray tasks it launched, but there is no cluster-wide admission queue to
cancel a query queued on another driver.
```

## A large query runs out of memory

Stateful operators hold state in memory by default. Pass `spill=True` to let
aggregation, join and sort spill to disk under pressure, and `distributed=True` with
`num_workers=` to spread the work across machines. Both are off by default. They add
overhead that only pays for itself on a big job.

```python
# docs: skip
out = ds.group_by("x").agg(total=bt.col("y").sum()).collect(spill=True)
```

## Check what remote workers need

A distributed UDF stage that a worker cannot rebuild fails late: after the cluster scales up and a model loads, on the first batch, with `ModuleNotFoundError`. `explain(requirements=True)` finds that on the driver first. It serializes every UDF stage exactly as a worker would receive it, then lists the installed packages it needs with versions, any local module that a worker has only if you ship it, and the serialized size. A stage that cannot be serialized at all is an `error`, and a local or missing module is a `warn`.

```python
def double(batch):
    return batch

report = ds.map_batches(double).explain(requirements=True)
print(report.splitlines()[-2])
# worker requirements: ok
```

A function from your own `models.py` shows up as `models [local: .../models.py; ship it]`. Ship it with `ray.init(runtime_env={"py_modules": [...]})` or a `working_dir`, or install it on the workers. `format="json"` gives the same report under a `"requirements"` key. Whether the workers' images actually carry the listed packages is still for the cluster to answer.

:::{warning}
The report is not yet verified against a failing run on a live Ray cluster; see [`tests/PENDING_VERIFICATION.md`](https://github.com/stephenoffer/batcher/blob/main/tests/PENDING_VERIFICATION.md).
:::

## See also

- {doc}`Explain plans </user-guide/operate/tuning/explain-plans>`: the first thing to read when the answer or the
  runtime surprises you, and how to tell whether a predicate reached the scan.
- {doc}`Performance and memory </user-guide/operate/tuning/performance>`: caching, spill tuning, reading a query
  plan.
- {doc}`Exceptions API </api/operations/exceptions>`: the reference for every type in the table above,
  including the attributes they carry.
- {doc}`Data quality </user-guide/trust/data-quality>`: turn "the answer looks wrong" into an assertion that
  fails loudly, with the offending rows quarantined.
- {doc}`Observability </user-guide/operate/running/observability>`: the event stream, the progress reporter, and
  {py:func}`bt.start_ui() <batcher.start_ui>` for watching a running query.
- {doc}`Spilling </architecture/deep-dives/memory/spilling>`: what `spill=True` actually does, and why a spilled
  query gets slower rather than dying.
- {doc}`Distributed fault tolerance </architecture/fault-tolerance>`: diagnosing a
  failed task, shuffle, or node.
- {doc}`Unstable nodes </user-guide/operate/running/unstable-nodes>`: when the job is failing because
  the GPUs and nodes under it are, and the query itself is fine.
- {doc}`Configuration options </configuration/options>`: every tunable and its default.
- {doc}`Agent skills </agents>`: `debug-a-batcher-query` is the triage tree a
  coding agent follows, organized by symptom, with the bisect procedure against DuckDB.
- {doc}`/cookbook/operations/error_handling`: catching the failure you meant to catch, as a script.
