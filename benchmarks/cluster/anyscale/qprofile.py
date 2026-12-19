"""Profile named Batcher queries on the machine a job runs on: wall and CPU per parallelism.

`run.py` says how far Batcher is behind on a query; this says where the time goes on the box
that measured it. A gap that appears on a 64-core node and not on a laptop is a scaling
problem, and it shows up here as wall time that stops falling, or rises, as parallelism grows
while CPU time keeps climbing. After the sweep it prints `explain(analyze=True)` at the
default parallelism, so the operator that owns the time is named.

Run it as a job step (see `submit.py`):

    sh python benchmarks/cluster/anyscale/qprofile.py --benchmark tpcds --scale 10 \
        --query tpcds-q95,tpcds-q67 --parallelism 0,8,16,32

`--frame` profiles DataFrame expressions instead, each evaluated with `ds` bound to
`bt.from_arrow` of one benchmark table and `bt` to the package:

    sh python benchmarks/cluster/anyscale/qprofile.py --benchmark tpch --scale 1 \
        --frame lineitem --query "ds.count()" --query "ds.tail(10)"

`--config section.field=value` (repeatable) sets an engine option for the whole run, such as
`--config optimizer.common_subplan_max_bytes=0` to profile with subplan reuse off.
`--source DIR` scans the suite's Parquet under DIR, as `run.py --scan --source DIR` does,
instead of profiling in-memory tables.

`--phases` splits each query's wall time at the engine boundary, the median over `--repeat`
runs: the Python control plane, the FFI crossing and setup (argument import, input
normalization, result export), and the engine's own execution stopwatch (`query.wall_ns`).
It is the view for a small query whose `explain(analyze=True)` puts its time "elsewhere".

`--engine duckdb` runs the same queries on DuckDB over the same `--source` Parquet, bound
the way `run.py --scan` binds it (`engines.duckdb.DuckDBEngine.sql_runner_scan`), so `perf`
can attribute the other engine's time on the same box. Only wall and CPU time are reported.

`--cprofile N` also profiles one warm run of each query with `cProfile` and prints its `N`
costliest functions by cumulative time, with the time `explain()` alone takes. That is the view
for a query whose `explain(analyze=True)` puts its time "elsewhere": planning, optimization and
the control plane, where `perf` sees only the interpreter.
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import importlib
import io
import pstats
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import batcher as bt
from batcher.config import active_config, set_config
from envinfo import require_release_build
from sources import tables as src

_SUITES = {
    "tpch": "suites.standard.tpch",
    "tpcds": "suites.standard.tpcds",
    "clickbench": "suites.standard.clickbench",
    "h2o-groupby": "suites.h2o.groupby",
}


def _set_parallelism(parallelism: int) -> None:
    base = active_config()
    set_config(base.replace(execution=dataclasses.replace(base.execution, parallelism=parallelism)))


def _apply_config(settings: list[str]) -> None:
    """Set each `section.field=value` on the active config, typed like the field it replaces."""
    cfg = active_config()
    for setting in settings:
        path, raw = setting.split("=", 1)
        section, field = path.split(".")
        sub = getattr(cfg, section)
        value = type(getattr(sub, field))(raw)
        cfg = cfg.replace(**{section: dataclasses.replace(sub, **{field: value})})
    set_config(cfg)


def _run(build: Callable[[], object]) -> object:
    """Build the query and, when it is a `Dataset`, collect it."""
    out = build()
    return out.to_arrow() if isinstance(out, bt.Dataset) else out


def _timed(build: Callable[[], object], repeat: int) -> tuple[float, float]:
    """`(wall_ms, cpu_ms)` of the fastest of `repeat` runs."""
    best = (float("inf"), 0.0)
    for _ in range(repeat):
        t0, c0 = time.perf_counter(), time.process_time()
        _run(build)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        if wall < best[0]:
            best = (wall, cpu)
    return best[0] * 1000, best[1] * 1000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", choices=sorted(_SUITES), required=True)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument(
        "--query",
        action="append",
        required=True,
        help="comma-separated query names, or with --frame one Python expression (repeatable)",
    )
    p.add_argument("--frame", default=None, help="profile expressions over `ds` = this table")
    p.add_argument("--parallelism", default="0", help="comma-separated levels; 0 = all cores")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--config", action="append", default=[], help="section.field=value")
    p.add_argument("--source", default=None, help="scan Parquet under this base (run.py --scan)")
    p.add_argument("--cprofile", type=int, default=0, help="print the N costliest functions")
    p.add_argument("--engine", choices=("batcher", "duckdb"), default="batcher")
    p.add_argument("--phases", action="store_true", help="split wall time at the engine call")
    args = p.parse_args()
    if args.engine == "duckdb":
        _profile_duckdb(args)
        return
    require_release_build()
    _apply_config(args.config)

    levels = [int(x) for x in args.parallelism.split(",")]
    if args.source is not None:
        uris = src.table_uris(args.benchmark, args.scale, args.source)
        renames = src.scan_rename(args.benchmark, uris)
        bound = {name: bt.read.parquet(uri) for name, uri in uris.items()}
        bound = {n: d.rename(renames[n]) if renames.get(n) else d for n, d in bound.items()}
    else:
        needed = None if args.frame is None else [args.frame]
        tables = src.load_tables(args.benchmark, args.scale, needed=needed)
        bound = {name: bt.from_arrow(table) for name, table in tables.items()}
    builds: dict[str, Callable[[], object]] = {}
    if args.frame is not None:
        ds = bound[args.frame]
        for text in args.query:
            builds[text] = lambda text=text: eval(text, {"bt": bt, "ds": ds})
    else:
        queries = importlib.import_module(_SUITES[args.benchmark]).QUERIES
        names = [n for arg in args.query for n in arg.split(",")]
        missing = [n for n in names if n not in queries]
        if missing:
            raise SystemExit(f"unknown queries {missing}; known: {sorted(queries)[:5]}...")
        sess = bt.Session()
        for name, ds in bound.items():
            sess.register(name, ds)
        builds = {n: lambda sql=queries[n]: sess.sql(sql) for n in names}
    for name, build in builds.items():
        _run(build)  # the cold run: compile, learn, warm caches
        for level in levels:
            _set_parallelism(level)
            wall, cpu = _timed(build, args.repeat)
            print(
                f"PROFILE {name} parallelism={level} wall_ms={wall:.1f} cpu_ms={cpu:.1f} "
                f"cores_busy={cpu / wall:.1f}",
                flush=True,
            )
        _set_parallelism(0)
        if args.phases:
            _phases(name, build, args.repeat)
            continue
        out = build()
        if isinstance(out, bt.Dataset):
            print(out.explain(analyze=True), flush=True)
        if args.cprofile:
            _cprofile(name, build, args.cprofile)


def _phases(name: str, build: Callable[[], object], repeat: int) -> None:
    """Print where a query's wall time goes: Python, or each native entry point it calls.

    Every public function of the engine module is timed by name, so a control-plane read
    (`read_parquet*`) shows apart from the engine's own execution (`execute_plan*`, whose
    Parquet form reads its scans itself), and Python is what is left of the wall time.
    """
    import statistics
    import types
    from collections import defaultdict

    real = sys.modules["batcher._native"]
    spent: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    def timed(fn_name: str, fn: Callable[..., object]) -> Callable[..., object]:
        def call(*args: object, **kw: object) -> object:
            t0 = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                spent[fn_name] += time.perf_counter() - t0
                counts[fn_name] += 1

        return call

    # `_internal.native.engine` resolves the module through `sys.modules` on every call, so a
    # stand-in there wraps the engine for exactly this measurement and nothing else.
    proxy = types.ModuleType("batcher._native")
    proxy.__dict__.update(real.__dict__)
    for attr, fn in real.__dict__.items():
        if callable(fn) and not isinstance(fn, type) and not attr.startswith("_"):
            proxy.__dict__[attr] = timed(attr, fn)
    runs: list[tuple[float, dict[str, float]]] = []
    sys.modules["batcher._native"] = proxy
    try:
        for _ in range(repeat):
            spent.clear()
            counts.clear()
            t0 = time.perf_counter()
            _run(build)
            runs.append((time.perf_counter() - t0, dict(spent)))
    finally:
        sys.modules["batcher._native"] = real

    total = statistics.median(r[0] for r in runs) * 1000
    names = sorted({n for _, by in runs for n in by}, key=lambda n: -runs[-1][1].get(n, 0.0))
    native = {n: statistics.median(by.get(n, 0.0) for _, by in runs) * 1000 for n in names}
    calls = " ".join(f"{n}={ms:.1f}ms/{counts[n]}" for n, ms in native.items() if ms >= 0.05)
    print(
        f"PHASES {name} total_ms={total:.2f} python_ms={total - sum(native.values()):.2f} "
        f"native: {calls}",
        flush=True,
    )


def _profile_duckdb(args: argparse.Namespace) -> None:
    """Time the named queries on DuckDB over `--source`, as `run.py --scan` binds them."""
    from engines.duckdb import DuckDBEngine

    if args.source is None or args.frame is not None:
        raise SystemExit("--engine duckdb needs --source and named queries")
    uris = src.table_uris(args.benchmark, args.scale, args.source)
    run = DuckDBEngine().sql_runner_scan(uris, src.scan_rename(args.benchmark, uris))
    queries = importlib.import_module(_SUITES[args.benchmark]).QUERIES
    for name in [n for arg in args.query for n in arg.split(",")]:
        build = lambda sql=queries[name]: run(sql)  # noqa: E731
        _run(build)
        wall, cpu = _timed(build, args.repeat)
        print(
            f"PROFILE {name} engine=duckdb wall_ms={wall:.1f} cpu_ms={cpu:.1f} "
            f"cores_busy={cpu / wall:.1f}",
            flush=True,
        )


def _cprofile(name: str, build: Callable[[], object], top: int) -> None:
    """Print the time `explain()` takes, then `top` functions of one warm run by cumulative time."""
    out = build()
    if isinstance(out, bt.Dataset):
        t0 = time.perf_counter()
        out.explain()
        print(f"CPROFILE {name} explain_ms={(time.perf_counter() - t0) * 1000:.1f}", flush=True)
    prof = cProfile.Profile()
    prof.enable()
    _run(build)
    prof.disable()
    text = io.StringIO()
    pstats.Stats(prof, stream=text).sort_stats("cumulative").print_stats(top)
    # The same run by own time: a control plane spread over thousands of small calls shows
    # nothing by cumulative time below the entry point, and everything this way.
    pstats.Stats(prof, stream=text).sort_stats("tottime").print_stats(top)
    print(f"CPROFILE {name}\n{text.getvalue()}", flush=True)


if __name__ == "__main__":
    main()
