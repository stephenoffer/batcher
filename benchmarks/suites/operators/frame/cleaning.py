"""Data-cleaning and inspection verbs a DataFrame user calls by name, raced for the first time.

Each is public API that no benchmark had called: `drop_nulls`, `fill_null`, `null_count`,
`nunique`, `with_row_index`, `tail`, `unnest`, `quantile`, `clip`, `iter_batches` and
`write.parquet`. Every one has a direct competitor spelling, which is what each case races.

`lineitem` has no nulls, so the null-handling cases read a copy with nulls placed by key
(`_nullable`), built once outside the timed region: `l_discount` is null on every seventh
order, `l_tax` on every second line number, and `l_shipmode` on every eleventh part. The struct
case reads a copy whose four measures are packed into one struct column.

Two cases are order-dependent by definition (`with_row_index`, `tail`) and carry no SQL: a
SQL engine's `row_number() OVER ()` promises no order over a parallel scan, so a DuckDB row
there would race a different question. The writer case pins `snappy` for every engine, so the
codec, which dominates a Parquet write, is not the variable.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from registry import suite

from ._engines import frame_case

if TYPE_CHECKING:
    from context import Context

cleaning = suite("ops-frame-cleaning", dataset="operators")

_NULLABLE_COLS = ["l_orderkey", "l_partkey", "l_extendedprice", "l_discount", "l_tax", "l_shipmode"]
_QS = (0.5, 0.9, 0.99)


def _nullable(ctx: Context) -> pa.Table:
    """`lineitem`'s measures with nulls placed by key, so every engine sees the same holes."""
    li = ctx.table("lineitem")

    def holes(col: str, key: str, mod: int) -> pa.ChunkedArray:
        k = li[key]
        on_key = pc.equal(pc.subtract(k, pc.multiply(pc.divide(k, mod), mod)), 0)
        return pc.if_else(on_key, pa.scalar(None, li[col].type), li[col])

    return pa.table(
        {
            "l_orderkey": li["l_orderkey"],
            "l_partkey": li["l_partkey"],
            "l_extendedprice": li["l_extendedprice"],
            "l_discount": holes("l_discount", "l_orderkey", 7),
            "l_tax": holes("l_tax", "l_linenumber", 2),
            "l_shipmode": holes("l_shipmode", "l_partkey", 11),
        }
    )


@cleaning.case("op-drop-nulls")
def drop_nulls(ctx: Context):
    """Rows complete in two of six columns, counted and summed: `drop_nulls(subset=...)`."""
    import batcher as bt

    def batcher(ds):
        kept = ds.drop_nulls(["l_discount", "l_shipmode"])
        return kept.agg(
            n=bt.col("l_orderkey").count(), s=bt.col("l_extendedprice").sum()
        ).to_arrow()

    def polars(lf):
        import polars as pl

        kept = lf.drop_nulls(["l_discount", "l_shipmode"])
        return kept.select(pl.len().alias("n"), pl.col("l_extendedprice").sum().alias("s"))

    sql = (
        "SELECT count(*) AS n, sum(l_extendedprice) AS s FROM {t} "
        "WHERE l_discount IS NOT NULL AND l_shipmode IS NOT NULL"
    )
    return frame_case(ctx, data=_nullable(ctx), batcher=batcher, polars=polars, sql=sql)


@cleaning.case("op-fill-null")
def fill_null(ctx: Context):
    """Net revenue with missing discount and tax read as zero: `fill_null({col: value})`."""
    import batcher as bt

    def batcher(ds):
        filled = ds.fill_null({"l_discount": 0.0, "l_tax": 0.0})
        net = bt.col("l_extendedprice") * (1 - bt.col("l_discount")) * (1 + bt.col("l_tax"))
        return filled.agg(net=net.sum()).to_arrow()

    def polars(lf):
        import polars as pl

        filled = lf.with_columns(pl.col("l_discount", "l_tax").fill_null(0.0))
        net = pl.col("l_extendedprice") * (1 - pl.col("l_discount")) * (1 + pl.col("l_tax"))
        return filled.select(net.sum().alias("net"))

    sql = (
        "SELECT sum(l_extendedprice * (1 - coalesce(l_discount, 0.0)) * "
        "(1 + coalesce(l_tax, 0.0))) AS net FROM {t}"
    )
    return frame_case(ctx, data=_nullable(ctx), batcher=batcher, polars=polars, sql=sql)


@cleaning.case("op-null-count")
def null_count(ctx: Context):
    """Missing values per column, one row: `null_count()`."""

    def batcher(ds):
        return ds.null_count().to_arrow()

    def polars(lf):
        return lf.null_count()

    def pyarrow(t):
        return pa.table({c: [t[c].null_count] for c in t.column_names})

    sql = (
        "SELECT " + ", ".join(f"count(*) - count({c}) AS {c}" for c in _NULLABLE_COLS) + " FROM {t}"
    )
    return frame_case(
        ctx, data=_nullable(ctx), batcher=batcher, polars=polars, sql=sql, pyarrow=pyarrow
    )


_NUNIQUE_COLS = ["l_orderkey", "l_partkey", "l_suppkey", "l_shipdate", "l_comment"]


@cleaning.case("op-nunique")
def nunique(ctx: Context):
    """Distinct values in five columns, one of them `l_comment` (millions of strings)."""

    def batcher(ds):
        return ds.select(*_NUNIQUE_COLS).nunique().to_arrow()

    def polars(lf):
        import polars as pl

        return lf.select(pl.col(c).n_unique().cast(pl.Int64) for c in _NUNIQUE_COLS)

    def pyarrow(t):
        return pa.table({c: [pc.count_distinct(t[c]).as_py()] for c in _NUNIQUE_COLS})

    sql = "SELECT " + ", ".join(f"count(DISTINCT {c}) AS {c}" for c in _NUNIQUE_COLS) + " FROM {t}"
    return frame_case(ctx, batcher=batcher, polars=polars, sql=sql, pyarrow=pyarrow)


@cleaning.case("op-with-row-index")
def with_row_index(ctx: Context):
    """Every thousandth row by position, with its index: `with_row_index` then a filter on it."""
    import batcher as bt

    def batcher(ds):
        indexed = ds.with_row_index("i")
        return (
            indexed.filter(bt.col("i") % 1000 == 0)
            .select("i", "l_orderkey", "l_quantity")
            .to_arrow()
        )

    def polars(lf):
        import polars as pl

        indexed = lf.with_row_index("i").with_columns(pl.col("i").cast(pl.Int64))
        return indexed.filter(pl.col("i") % 1000 == 0).select("i", "l_orderkey", "l_quantity")

    def pyarrow(t):
        idx = pa.array(range(0, t.num_rows, 1000), pa.int64())
        picked = t.select(["l_orderkey", "l_quantity"]).take(idx)
        return picked.add_column(0, "i", idx)

    return frame_case(ctx, batcher=batcher, polars=polars, pyarrow=pyarrow)


@cleaning.case("op-tail")
def tail(ctx: Context):
    """The last ten rows, all sixteen columns: `tail(10)`."""

    def batcher(ds):
        return ds.tail(10).to_arrow()

    def polars(lf):
        return lf.tail(10)

    def pyarrow(t):
        return t.slice(max(t.num_rows - 10, 0))

    return frame_case(ctx, batcher=batcher, polars=polars, pyarrow=pyarrow)


def _packed(ctx: Context) -> pa.Table:
    """`lineitem`'s key plus four measures packed into one struct column `s`."""
    li = ctx.table("lineitem")
    fields = ["l_quantity", "l_extendedprice", "l_discount", "l_shipmode"]
    return pa.table(
        {
            "l_orderkey": li["l_orderkey"],
            "s": pa.StructArray.from_arrays([li[f].combine_chunks() for f in fields], names=fields),
        }
    )


@cleaning.case("op-unnest-struct")
def unnest_struct(ctx: Context):
    """Revenue by ship mode, read out of a struct column: `unnest("s")` then a group-by."""
    import batcher as bt

    def batcher(ds):
        flat = ds.unnest("s")
        rev = (bt.col("l_extendedprice") * (1 - bt.col("l_discount"))).sum()
        return flat.group_by("l_shipmode").agg(rev=rev, qty=bt.col("l_quantity").sum()).to_arrow()

    def polars(lf):
        import polars as pl

        flat = lf.unnest("s")
        rev = (pl.col("l_extendedprice") * (1 - pl.col("l_discount"))).sum().alias("rev")
        return flat.group_by("l_shipmode").agg(rev, pl.col("l_quantity").sum().alias("qty"))

    sql = (
        "SELECT l_shipmode, sum(l_extendedprice * (1 - l_discount)) AS rev, sum(l_quantity) AS qty "
        "FROM (SELECT l_orderkey, unnest(s) FROM {t}) GROUP BY l_shipmode"
    )
    return frame_case(ctx, data=_packed(ctx), batcher=batcher, polars=polars, sql=sql)


@cleaning.case("op-quantile")
def quantile(ctx: Context):
    """Exact median, p90 and p99 of `l_extendedprice` (linear interpolation): `quantile`."""
    names = [f"q{int(q * 100)}" for q in _QS]

    def one_row(values) -> pa.Table:
        return pa.table({n: [v] for n, v in zip(names, values, strict=True)})

    def batcher(ds):
        return one_row(ds.quantile("l_extendedprice", list(_QS)))

    def polars(lf):
        import polars as pl

        col = pl.col("l_extendedprice")
        return lf.select(
            col.quantile(q, interpolation="linear").alias(n)
            for q, n in zip(_QS, names, strict=True)
        )

    def pyarrow(t):
        return one_row(
            pc.quantile(t["l_extendedprice"], q=list(_QS), interpolation="linear").to_pylist()
        )

    cols = ", ".join(
        f"quantile_cont(l_extendedprice, {q}) AS {n}" for q, n in zip(_QS, names, strict=True)
    )
    sql = f"SELECT {cols} FROM {{t}}"
    return frame_case(ctx, batcher=batcher, polars=polars, sql=sql, pyarrow=pyarrow)


@cleaning.case("op-clip")
def clip(ctx: Context):
    """Two measures clamped into `[0.03, 30]`, then summed: `clip(lower, upper)`."""
    import batcher as bt

    def batcher(ds):
        clamped = ds.select("l_quantity", "l_tax").clip(0.03, 30.0)
        return clamped.agg(q=bt.col("l_quantity").sum(), t=bt.col("l_tax").sum()).to_arrow()

    def polars(lf):
        import polars as pl

        clamped = lf.select(pl.col("l_quantity", "l_tax").clip(0.03, 30.0))
        return clamped.select(
            pl.col("l_quantity").sum().alias("q"), pl.col("l_tax").sum().alias("t")
        )

    sql = (
        "SELECT sum(greatest(least(l_quantity, 30.0), 0.03)) AS q, "
        "sum(greatest(least(l_tax, 30.0), 0.03)) AS t FROM {t}"
    )
    return frame_case(ctx, batcher=batcher, polars=polars, sql=sql)


_STREAM_COLS = ["l_orderkey", "l_partkey", "l_quantity", "l_extendedprice"]


def _batches_summary(batches) -> pa.Table:
    """Rows and quantity total over a stream of Arrow record batches, folded batch by batch."""
    rows, qty = 0, 0.0
    for b in batches:
        rows += b.num_rows
        qty += pc.sum(b.column("l_quantity")).as_py() or 0.0
    return pa.table({"rows": [rows], "qty": [qty]})


@cleaning.case("op-iter-batches")
def iter_batches(ctx: Context):
    """A filtered projection consumed as a stream of batches: `iter_batches()`."""
    import batcher as bt

    def batcher(ds):
        stream = ds.filter(bt.col("l_discount") > 0.05).select(*_STREAM_COLS).iter_batches()
        return _batches_summary(stream)

    def polars(lf):
        import polars as pl

        stream = lf.filter(pl.col("l_discount") > 0.05).select(_STREAM_COLS).collect_batches()
        return pl.from_arrow(_batches_summary(df.to_arrow() for df in stream))

    def pyarrow(t):
        kept = t.filter(pc.greater(t["l_discount"], 0.05)).select(_STREAM_COLS)
        return _batches_summary(kept.to_batches())

    return frame_case(ctx, batcher=batcher, polars=polars, pyarrow=pyarrow)


_WRITE_COLS = [
    "l_orderkey",
    "l_partkey",
    "l_suppkey",
    "l_quantity",
    "l_extendedprice",
    "l_shipdate",
    "l_shipmode",
]


def _rows_written(path: Path) -> pa.Table:
    """Rows in every Parquet file at `path`, read from the footers alone; then `path` is removed."""
    files = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
    rows = sum(pq.read_metadata(f).num_rows for f in files)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return pa.table({"rows": [rows]})


@cleaning.case("op-write-parquet")
def write_parquet(ctx: Context):
    """Seven columns of `lineitem` written to local Parquet with snappy: `write.parquet`."""
    root = Path(tempfile.mkdtemp(prefix="bt-op-write-"))
    li = ctx.table("lineitem").select(_WRITE_COLS)

    def batcher(ds):
        ds.write.parquet(root / "bt", compression="snappy")
        return _rows_written(root / "bt")

    def polars(lf):
        import polars as pl

        lf.sink_parquet(root / "pl.parquet", compression="snappy")
        return pl.from_arrow(_rows_written(root / "pl.parquet"))

    def pyarrow(t):
        pq.write_table(t, root / "pa.parquet", compression="snappy")
        return _rows_written(root / "pa.parquet")

    fns = frame_case(ctx, data=li, batcher=batcher, polars=polars, pyarrow=pyarrow)
    if "duckdb" in set(ctx.names()):
        import duckdb

        from engines.duckdb import match_batcher_budget

        con = duckdb.connect()
        match_batcher_budget(con)
        con.register("t_arrow", li)
        con.execute("CREATE TABLE t AS SELECT * FROM t_arrow")
        con.unregister("t_arrow")
        target = root / "duck.parquet"

        def duck() -> pa.Table:
            con.execute(f"COPY t TO '{target}' (FORMAT parquet, COMPRESSION snappy)")
            return _rows_written(target)

        fns["duckdb"] = duck
    return fns
