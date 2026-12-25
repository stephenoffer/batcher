# Writing to a database

This page covers writing rows back into a SQL database: appending a load, and maintaining an operational table one key at a time with upserts, updates and deletes. The write takes the same connection URI as {doc}`the read </integrations/databases/databases>`, and reaches MySQL, Oracle and SQL Server through their Python drivers as well as the databases ADBC covers.

| | |
| --- | --- |
| **Write** | {py:meth}`ds.write.sql(table, uri=..., mode=...) <batcher.api.io_namespace.writer.Writer.sql>` |
| **Modes** | `append`, `overwrite`, `upsert`, `update`, `delete`, `delete_insert` |
| **Backends** | ADBC for a bulk append where a driver exists, any PEP 249 driver otherwise |
| **Extra** | the per-database driver, such as `pip install psycopg` or `pip install pymysql` |
| **Transactions** | one per write call, and one per shard of a distributed write unless it's `staged=True` |
| **Credentials** | A secret reference such as `password="env:VAR"`, resolved on the worker |

## What each mode does

An analytics table is loaded. An operational table is *maintained*: a batch of orders is upserted onto the keys it already has, a set of expired sessions is deleted, a scored column is updated in place. `mode` is which of those a write is.

| Mode | Effect | Needs `key_columns` |
| --- | --- | --- |
| `append` | Insert every row. Creates the table if it is absent. | No |
| `overwrite` | Replace the table's contents with these rows. | No |
| `upsert` | Insert each row, or update the one already holding its key. | Yes |
| `update` | Update the rows whose keys match. Inserts nothing. | Yes |
| `delete` | Delete the rows whose keys match. | Yes |
| `delete_insert` | Delete these keys, then insert these rows, in one transaction. | Yes |

`append` is the default. A write that says nothing about keys should add rows, not replace a table.

```python
import os
import sqlite3
import tempfile

import batcher as bt

db = os.path.join(tempfile.mkdtemp(), "shop.db")
uri = f"sqlite:///{db}"

orders = bt.from_pydict({"id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})
orders.write.sql("orders", uri=uri, mode="append", key_columns="id")

changes = bt.from_pydict({"id": [2, 4], "amount": [99.0, 40.0]})
changes.write.sql("orders", uri=uri, mode="upsert", key_columns="id")

print(bt.read.sql("SELECT * FROM orders", uri=uri).sort("id").to_pydict())
```

```text
{'id': [1, 2, 3, 4], 'amount': [10.0, 20.0, 30.0, 40.0]}
```

Order `2` was updated in place and order `4` was inserted. That is one statement per chunk of rows, not one round trip per row.

## Pass `key_columns` on the write that creates the table

An upsert detects a conflict through the target table's `PRIMARY KEY` or a `UNIQUE` constraint. It does not use the column list you passed as a filter, because no database works that way.

So a table created by an earlier `append` that named no `key_columns` has no key to conflict on, and a later upsert against it cannot work. PostgreSQL, SQLite and DuckDB raise. **MySQL raises nothing and duplicates every row instead.**

`key_columns` is therefore accepted on every mode, not only the keyed ones. On `append` it does nothing to the write and everything to the table Batcher creates:

```python
import os
import sqlite3
import tempfile

import batcher as bt

db = os.path.join(tempfile.mkdtemp(), "shop.db")
bt.from_pydict({"id": [1], "amount": [10.0]}).write.sql(
    "orders", uri=f"sqlite:///{db}", mode="append", key_columns="id"
)
conn = sqlite3.connect(db)
print(conn.execute("SELECT sql FROM sqlite_master WHERE name = 'orders'").fetchone()[0])
conn.close()
```

```text
CREATE TABLE "orders" ("id" INTEGER NOT NULL, "amount" REAL, PRIMARY KEY ("id"))
```

Writing into a table you created yourself needs none of this. Batcher creates a table only when one is absent, and `create_table=False` turns even that off.

## Semantics the mode name does not show

Three behaviors decide whether the result is right, and the mode name shows none of them.

An upsert of a subset of columns is a column-level merge rather than a row replacement.
Write `id` and `status` into a table that also has `amount`, and only `status` changes;
`amount` keeps the value it had. That is what `ON CONFLICT DO UPDATE SET` does, and it is
usually what you want, because two pipelines can then maintain different columns of the same
key without reading each other's. It is the opposite of `ds.write.mongo`, whose upsert
*replaces* the document, so a column absent from the frame is lost there.

A repeated key inside one write needs `sequence_by` to have a defined winner. `upsert`, `update` and `delete` bind one statement per row, so without it the last row for a key wins, in frame order, which a distributed write does not fix. The sink logs a warning when it sees a repeated key and no `sequence_by`. `delete_insert` deletes the key once and then inserts every row, so a repeated key becomes a repeated row and the target's own key constraint rejects it.

Pass `sequence_by="<column>"` and only the row with the greatest value per key is written, in every keyed mode including `delete_insert`. A batch write applies it across the whole frame before any shard writes, as one {py:meth}`ds.distinct(subset=key_columns, keep="last", order_by=sequence_by) <batcher.Dataset.distinct>`, so two shards can't each commit their own winner. A streaming write applies it to each micro-batch, which is the unit it commits. A null sequence value never beats a non-null one. A tie keeps one of the tied rows, and which one isn't defined.

A column the frame does not have is not written at all. For `append` that means the column
takes its database default, or `NULL`, and the write does not fail. For `upsert` it means
the column is not updated, which is the merge behavior above. Nothing warns either way,
because both are ordinary SQL. If the frame's shape is meant to match the table, check it.

## Which backend serves the write

You do not choose. Two things decide it.

Row-level DML is not expressible as an Arrow ingest: `adbc_ingest` appends a table and has no disposition meaning "update the rows holding these keys". Reach is the other half, because ADBC has drivers for PostgreSQL, SQLite, DuckDB, Snowflake, BigQuery and FlightSQL, which leaves MySQL, MariaDB, Oracle and SQL Server with a PEP 249 driver and nothing else.

| Write | Backend |
| --- | --- |
| `append` or `overwrite`, ADBC driver installed | ADBC, Arrow in bulk |
| `append` or `overwrite`, no ADBC driver installed | the PEP 249 driver for the scheme |
| Any keyed mode | the PEP 249 driver for the scheme |
| `module=` or `connection=` given | that PEP 249 driver |

Availability is part of it, not just the scheme. `sqlite3` ships with Python and `adbc_driver_sqlite` is an extra almost nobody has, so a `sqlite://` write takes the DB-API path unless the ADBC driver is actually installed.

Name a backend explicitly by calling the sink rather than the shortcut: `ds.write(table, "adbc", ...)` or `ds.write(table, "dbapi", ...)`.

### Which PEP 249 driver

There is no single Python driver for PostgreSQL or for MySQL, and which one is installed is usually a decision some other part of your stack made years ago. Each scheme carries the drivers that speak it in preference order, and the first one that imports is used.

| Scheme | Drivers tried, in order |
| --- | --- |
| `postgresql` and the PostgreSQL-wire schemes | `psycopg`, `psycopg2`, `pg8000` |
| `mysql` and the MySQL-wire schemes | `pymysql`, `MySQLdb`, `mysql.connector` |
| `oracle` | `oracledb`, `cx_Oracle` |
| `sqlite` | `sqlite3` |
| `duckdb` | `duckdb` |
| `clickhouse` | `clickhouse_driver` |

For anything else, name the driver yourself with `module=` and `connect_kwargs=`. That is also the answer for `pyodbc`, whose DSN names a driver rather than a dialect, so nothing about the dialect can be inferred from it. Pass `dialect=` alongside it so identifier quoting and the upsert spelling are still right.

## How an upsert is spelled

`INSERT`, `UPDATE` and `DELETE` are ANSI SQL. Upsert is not, and three incompatible spellings cover essentially every operational database in use.

| Spelling | Dialects |
| --- | --- |
| `INSERT ... ON CONFLICT (key) DO UPDATE SET ...` | PostgreSQL, SQLite, DuckDB, CockroachDB, TimescaleDB, AlloyDB, YugabyteDB |
| `INSERT ... ON DUPLICATE KEY UPDATE ...` | MySQL, MariaDB, TiDB, SingleStore, Percona |
| `MERGE INTO ... WHEN MATCHED ... WHEN NOT MATCHED ...` | SQL Server, Oracle, Snowflake, BigQuery, Redshift |

A dialect outside those three is refused rather than guessed at, and the error names `mode="delete_insert"`: the same intent built from ANSI SQL alone, run inside one transaction.

One semantic difference is worth knowing because it is invisible in the SQL. `ON DUPLICATE KEY` has no conflict target: MySQL matches on **any** unique index, not on the columns you named. A table with a second unique index will therefore update rows a PostgreSQL `ON CONFLICT (id)` would have inserted. That is how MySQL defines it.

## Transactions

One `write` call is one transaction. Every chunk of every statement runs, then a single commit. A write that fails rolls back whole, so a partial batch is never visible.

`overwrite` empties the table with `DELETE FROM` rather than `TRUNCATE`, deliberately. Truncation is DDL on several engines and commits the surrounding transaction implicitly, which would publish the empty table before the new rows were written. A crash between the two would have destroyed the table's contents.

A distributed write is one transaction per shard, not one across the cluster. That is safe for `upsert`, `update` and `delete`, because a shard only ever touches the keys its own rows name and a re-run converges on the same table. It isn't atomic for `append`: a failure on the last shard leaves the earlier shards' rows published. `overwrite` is refused past the first shard, because every shard would empty the one table they all target.

`staged=True` makes an `append` or `overwrite` atomic across every shard. Each shard writes into its own staging table, named `<table>__bt_stage_<token>`, in the same schema as the target. Once every shard has succeeded, the driver publishes them in one transaction: an `overwrite` runs `DELETE FROM` on the target, then each staging table is copied in with `INSERT ... SELECT`. A failure before or during that transaction leaves the target unchanged. The staging tables are dropped afterwards whether the publish succeeded or not.

```python
# docs: skip
ds.write.sql("orders", uri="postgresql://db/shop", mode="overwrite", staged=True)
```

The price is a second copy. Every row is written into a staging table and then copied again, server-side, into the target. The write also needs permission to create and drop tables in the target's schema. A write whose shards fail never reaches the publish, so their staging tables are left behind. Find them by the `__bt_stage_` marker in the name. The keyed modes can't be staged. They're idempotent per key, so re-running a failed write finishes it. A {doc}`lakehouse table </user-guide/moving-data/lakehouse>` commits atomically by construction and needs no second copy.

## Streaming into a table

A `trigger=` turns the same call into a streaming query: each micro-batch is one write, in
one transaction, against the same table.

```python
# docs: skip
import batcher as bt

query = bt.read.kafka("orders").write(
    "orders",
    "dbapi",
    uri="postgresql://db/shop",
    mode="upsert",
    key_columns="order_id",
    trigger=bt.Trigger.processing_time("30 seconds"),
    checkpoint="s3://ckpt/orders",
)
```

Use `mode="upsert"`, not `mode="append"`, and the reason is exactly-once. The engine
records a micro-batch's source offset before processing it, so a crash between processing
and committing leaves a batch the next run replays. An append writes those rows a second
time. An upsert writes the same keys to the same values, so the table ends in the state it
would have reached without the crash. Batcher does not warn about at-least-once delivery for
a keyed mode for that reason.

That guarantee is about the table's final rows, and it holds only when three conditions do.
The replay must compute the same values, so a column derived from the current time, a random
draw, or a model with nondeterministic output can land a different value on replay. The
database must have no side effect per statement, because a trigger, an audit log, or a
change-data-capture feed on the target sees the replayed statements a second time. No other
writer may change those keys between the crash and the replay, because the replay writes the
batch's values over whatever is there, including a newer one. A Delta stream's
`(app_id, batch_id)` transaction is stronger: it skips a batch already committed rather than
rewriting it, so none of the three conditions applies there.

This is the shape Spark spells as `foreachBatch` plus a hand-written `MERGE`.
{py:meth}`ds.write.for_each_batch <batcher.api.io_namespace.writer.Writer.for_each_batch>`
is still there for a write that needs more than one statement per batch.

## Retries

A deadlock, a serialization failure, a lock-wait timeout or a dropped connection is the server saying "run this again". Each is retried with jittered exponential backoff. `retries=` sets how many extra attempts, and `retries=0` turns it off. Anything unrecognized is raised immediately, so a syntax error or a constraint violation fails fast instead of spending the retry budget.

A retry re-runs a transaction the server already rolled back, so it starts from the state the first attempt did. The one case no retry can decide is a commit whose answer never arrived. A keyed mode absorbs the repeat, so it is retried. An `append` would store the rows twice, so it raises `BackendError` saying the outcome is unknown.

The same rule covers a worker lost during a distributed `append`. Its shard may already have committed, so Batcher raises `BackendError` rather than run it again, and rows from other shards may already be in the table. Use `staged=True`, or a keyed mode wherever keys exist, so that losing a worker costs a retry and not the write. This holds for every sink that commits per shard, including Snowflake, BigQuery, ClickHouse and the document stores.

## Bring your own connection

Pass `connection=` to write through a PEP 249 connection you already hold, the way `pandas.to_sql(name, con)` takes one. Batcher never closes it, and by default never commits it either, so the write can be one statement inside a larger unit of work you commit yourself.

```python
import sqlite3
import tempfile
from pathlib import Path

import batcher as bt

db = Path(tempfile.mkdtemp()) / "shop.db"
conn = sqlite3.connect(db)
# The table must already exist on this path -- see the note below the example.
conn.execute('CREATE TABLE orders ("id" INTEGER PRIMARY KEY, "amount" REAL)')

bt.from_pydict({"id": [1], "amount": [10.0]}).write(
    "orders", "dbapi", connection=conn, dialect="sqlite", mode="append", key_columns=("id",)
)
bt.from_pydict({"id": [2], "amount": [20.0]}).write(
    "orders", "dbapi", connection=conn, dialect="sqlite", mode="append", key_columns=("id",)
)
conn.commit()  # both writes become visible together

print(conn.execute("SELECT count(*) FROM orders").fetchone()[0])
conn.close()
```

```text
2
```

Pass `commit_writes=True` to have Batcher commit a borrowed connection instead. A connection cannot be shipped to a worker, so `connection=` is single-node; `uri=` is what scales out.

The table must already exist on this path, which is why the example creates it. Batcher creates a missing table by asking whether it exists first, and on PostgreSQL a statement that fails aborts the entire transaction. Asking about a table that is not there would therefore destroy work the caller did before handing the connection over. Batcher will not do that to a connection it does not own. Use `uri=` if you want the table created for you.

## What this costs

The DB-API path materializes every value as a Python object. A cursor is row-shaped, and there is no way to hand a driver a column. The conversion is column-wise and once per chunk rather than once per row, but it is real, and it is why a plain append to a database ADBC covers still goes through ADBC.

`rows_per_statement` is the chunk size and defaults to 1,000. It is not only a throughput knob: several wire protocols cap the parameters one statement may carry, and PostgreSQL's limit of 65,535 means a ten-column insert overflows at 6,554 rows. Raise it for a narrow table, lower it if a driver complains about statement size.

A driver accepts the Python types it knows, and Arrow produces some that it does not. `decimal.Decimal` is the usual one. SQLite has no decimal type and its driver refuses to adapt one. Batcher will not choose a lossy encoding on your behalf, so the write raises naming the columns being bound. Cast the column first, with `ds.cast({"amount": "float64"})`, or register an adapter with your driver.

## Requirements and limitations

Nested Arrow types have no portable SQL column type. `create_table` refuses a list, a struct or a map rather than picking an encoding for you. Create the table yourself with the encoding you want and write into it with `mode="append"`, or flatten the column first.

A row whose key column is null matches no row on any database, because SQL equality against null is unknown rather than true. Such rows are counted and reported at warning level rather than silently doing nothing.

`update` and `delete` do not report which keys matched nothing. The server's affected-row count is recorded on the manifest as `stats["affected_rows"]` where the driver reports one, which is the closest available signal.

There is no cross-shard transaction for the keyed modes, and none for `append` or `overwrite` without `staged=True`. There is no cross-*call* transaction either, so two `write` calls are two transactions unless you pass your own `connection=` and commit it yourself.

Each write opens and closes its own connection. For a batch job that is one connect. For a streaming query it is one per micro-batch, so a one-second trigger dials the database once a second and a distributed stream does so once per shard. Check the server's connection limit before running a short trigger interval across many workers, or hold the connection yourself with `connection=` on a single-node stream.

The MySQL type map uses `TEXT` for string columns, and MySQL cannot index a `TEXT` column without a prefix length. A table with a string primary key therefore has to be created by hand there. An integer or date key is unaffected.

## The operational stores use the same vocabulary

MongoDB, Elasticsearch, DynamoDB, Cassandra, Redis and HBase take the same `mode` words a SQL table does. Each store implements the modes it can express and declines the rest by name rather than approximating them.

| Sink | Modes | Bulk primitive |
| --- | --- | --- |
| {py:meth}`ds.write.mongo <batcher.api.io_namespace.writer.Writer.mongo>` | `upsert`, `append`, `overwrite`, `delete` | one `bulk_write` per batch |
| {py:meth}`ds.write.elasticsearch <batcher.api.io_namespace.writer.Writer.elasticsearch>` | `upsert`, `append`, `overwrite`, `delete` | `_bulk`, 1,000 documents per request |
| {py:meth}`ds.write.dynamodb <batcher.api.io_namespace.writer.Writer.dynamodb>` | `upsert`, `delete` | `BatchWriteItem`, 25 requests per call |
| {py:meth}`ds.write.cassandra <batcher.api.io_namespace.writer.Writer.cassandra>` | `upsert`, `delete` | one prepared statement, run concurrently |
| {py:meth}`ds.write.redis <batcher.api.io_namespace.writer.Writer.redis>` | `upsert`, `delete` | one pipeline per batch |
| {py:meth}`ds.write.hbase <batcher.api.io_namespace.writer.Writer.hbase>` | `upsert`, `delete` | one happybase batch per Arrow batch |

All six default to `upsert` rather than to `ds.write`'s usual `overwrite`. These stores are maintained rather than replaced, and a destructive default would empty one on a call that never asked for it. DynamoDB, Elasticsearch and Cassandra can each report a partial failure inside a successful call, so their sinks read the response item by item rather than trusting the status. {doc}`Key-value stores </integrations/databases/key-value-stores>`, {doc}`MongoDB </integrations/databases/mongodb>` and {doc}`Elasticsearch </integrations/databases/elasticsearch>` cover the details per store.

## See also

- {doc}`SQL databases </integrations/databases/databases>`: the read path, connection URIs, pushdown, and parallel extraction.
- {doc}`Writing data </user-guide/moving-data/writing-data>`: save modes, partitioning, and the manifest, across every sink.
- {doc}`Lakehouse tables </user-guide/moving-data/lakehouse>`: `MERGE INTO`, CDC and time travel against Delta and Iceberg, where the commit is atomic across a cluster.
- {doc}`MongoDB </integrations/databases/mongodb>` and {doc}`Elasticsearch </integrations/databases/elasticsearch>`: the two document stores, with their own read paths and failure modes.
- {doc}`I/O API </api/relational/io>`: the reference.
