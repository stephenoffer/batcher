# How ten engines show a run, and where Batcher stands

**Status:** checked 2026-12-27 against each product's public documentation and this branch.

The question is what a person can find out about a query from the product's own UI. "Yes" for another product means its documentation says so. "Not stated" means the pages read do not mention it, which is not proof that it is missing. "Yes" for Batcher means a committed test covers it, in `tests/unit/test_observe*.py`.

## The comparison

| | Spark | Databricks | Snowflake | Trino | Flink | Ray | Dask | Daft | Polars Cloud | DuckDB | Batcher |
|---|---|---|---|---|---|---|---|---|---|---|---|
| List of past runs | Yes | Yes | Yes, 14 days | Recent only | Not stated | Jobs | No | In memory | Yes | Not stated | Yes, on disk |
| Search and filter runs | Yes | Yes | Yes | Not stated | Not stated | Logs only | No | Not stated | Not stated | Not stated | Yes |
| Runs grouped by query, with percentiles | Not stated | Not stated | Yes | Not stated | Not stated | Not stated | No | Not stated | Not stated | Not stated | Yes |
| Query text | Description | Yes | Yes | Yes | Not stated | Not stated | No | Not stated | Not stated | Yes, as a metric | Yes, for SQL |
| Plan graph with measurements | Yes | Yes | Yes | Stages | Yes | Not stated | Tasks | Yes | Yes | Tree or HTML | Yes |
| Plan before and after optimizing | Yes | Not stated | Not stated | Not stated | Not stated | Not stated | No | Not stated | Yes | Yes, as text | Yes, with the differences |
| Steps ranked by cost | Not stated | Yes | Yes | Not stated | By color | Not stated | No | By color | By percentage | Not stated | Yes, and by color |
| Timeline | Yes | Not stated | Not stated | Yes | Not stated | Download | Yes | Not stated | Not stated | Not stated | Phases and partitions |
| Progress while running | Stages | Status | Status | Percentage | Yes | Rows | Yes | Yes | Yes | Terminal bar | Phase, partitions, usual time |
| Measurements per step while running | Yes | Not stated | No | Yes | Yes | Yes | Yes | Yes | Yes | Not stated | **No** |
| Time and rows of each task or worker | Yes, with quantiles | Not stated | Not stated | Tasks | Subtasks | Per operator | Per worker | Tasks | Per stage | Not stated | **Finish times only** |
| Spilling | Yes | Not stated | Yes | Not stated | Not stated | Yes | By color | Planned | Not stated | Not stated | Yes |
| Files or partitions skipped | Not stated | Yes | Yes | Not stated | Not stated | Not stated | No | Not stated | Not stated | Row groups | **No** |
| Cancel from the UI | Stages | Yes | Separate page | Yes | REST | Not stated | Not stated | Not stated | Not stated | Not stated | Yes |
| Save or share a run | Event log | JSON, both ways | CSV of rows | JSON | Not stated | Trace | HTML | Not stated | Link | JSON, HTML | JSON, both ways |
| Compare two runs | Not stated | Not stated | Not stated | Not stated | Not stated | Not stated | Memory only | Not stated | Not stated | Not stated | Yes |
| Findings with advice | Not stated | Yes | Yes | Not stated | Back-pressure | Limited | Guidance | Slow steps | Yes | Not stated | Yes |
| What the optimizer learned from past runs | Not stated | Not stated | Not stated | Not stated | Not stated | Not stated | No | Not stated | Not stated | Not stated | Yes |
| Streaming queries | Yes | Not stated | Not stated | Not stated | Yes, with checkpoints | Not stated | No | Not stated | Not stated | Not stated | Throughput, lag, state |
| CPU and memory over time | Not stated | Not stated | Not stated | Not stated | Not stated | With Grafana | Yes | Planned | Not stated | Not stated | Yes, driver process |
| Workers | Yes | Not stated | Not stated | Not stated | Not stated | Yes | Yes | Tasks | Yes | None | List and sizes |
| All settings | Yes | Not stated | Not stated | Not stated | Yes | Not stated | Not stated | Not stated | Not stated | SQL | Yes, with what changed |
| Thread stacks | Yes | Not stated | Not stated | Not stated | Not stated | Yes | Profile | Not stated | Not stated | Not stated | Yes, Python side |
| Flame graph | Yes | Not stated | Not stated | Not stated | Yes | Yes | Yes | Not stated | Not stated | Not stated | **No** |
| Sign-in and permissions | Configurable | Yes | Yes | Yes | Not stated | Not stated | Not stated | No | Yes | Local | **No**, loopback by default |
| Prometheus or a REST API | Both | API | Views | Both | REST | Prometheus | Python | OpenTelemetry | Python | Functions | Both |

## Where Batcher does not match yet

Each of these needs work below the dashboard. Drawing them without it would mean inventing numbers.

1. **Measurements per step while a query runs.** The engine returns every step's measurements at once, when it finishes. It would have to publish counters during execution, with a benchmark showing that small queries do not pay for it.
2. **Rows and time for each partition.** The scheduler reports that a partition finished and when, so a straggler is visible. It does not report how many rows it had or how long it ran, so uneven data and a slow machine look the same. This changes `dist/`, which needs a recorded cluster run.
3. **Files and row groups skipped.** Parquet pruning happens and is not counted. The reader has to return how many it skipped.
4. **A flame graph.** A Python sampler would show one opaque frame for all the work done in Rust. It needs a native profiler.
5. **CPU and memory of each worker over time.** The charts cover the driver process. Per-worker figures are available through Ray's own metrics.
6. **Sign-in and permissions.** The dashboard binds to loopback, and refuses to cancel when bound more widely. A shared deployment needs a proxy in front of it.
7. **Streaming checkpoints.** Flink shows the history and size of checkpoints. Batcher shows the time each batch spends on one.

## Sources

Read on 2026-12-27.

- Spark 4.3: [web UI](https://spark.apache.org/docs/latest/web-ui.html), [monitoring](https://spark.apache.org/docs/latest/monitoring.html)
- Databricks: [query history](https://docs.databricks.com/aws/en/sql/user/queries/query-history), [query profile](https://docs.databricks.com/aws/en/sql/user/queries/query-profile)
- Snowflake: [query history and profile](https://docs.snowflake.com/en/user-guide/ui-snowsight-activity)
- Trino: [web UI](https://trino.io/docs/current/admin/web-interface.html)
- Flink: [back pressure](https://nightlies.apache.org/flink/flink-docs-stable/docs/ops/monitoring/back_pressure/), [checkpoints](https://nightlies.apache.org/flink/flink-docs-stable/docs/ops/monitoring/checkpoint_monitoring/), [flame graphs](https://nightlies.apache.org/flink/flink-docs-stable/docs/ops/debugging/flame_graphs/), [REST API](https://nightlies.apache.org/flink/flink-docs-stable/docs/ops/rest_api/) (read in part). These were read through a summary, so check exact labels before quoting them.
- Ray: [dashboard](https://docs.ray.io/en/latest/ray-observability/getting-started.html), [Ray Data monitoring](https://docs.ray.io/en/latest/data/monitoring-your-workload.html)
- Dask: [dashboard](https://docs.dask.org/en/stable/dashboard.html), [diagnosing performance](https://distributed.dask.org/en/stable/diagnosing-performance.html)
- Daft: [dashboard](https://docs.daft.ai/en/stable/observability/dashboard/), [observability post](https://www.daft.ai/blog/first-class-observability-in-daft), [progress indicators](https://docs.daft.ai/en/stable/observability/progress-indicators/)
- Polars: [query profile](https://docs.cloud.pola.rs/polars-cloud/run/query-profile/)
- DuckDB: [profiling](https://duckdb.org/docs/stable/dev/profiling), [EXPLAIN ANALYZE](https://duckdb.org/docs/stable/guides/meta/explain_analyze), [UI extension](https://duckdb.org/docs/stable/core_extensions/ui)
