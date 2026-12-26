"""Run a suite's queries several times each and record how busy the hardware was and what adapted.

The adaptive claim is a loop: a run measures, the measurement is written to the learned store,
and a later run reads it and decides differently. A benchmark that reports only wall times
cannot tell a loop that worked from one that never closed, so for every run of every query this
records, beside the wall clock:

* **CPU** on every node that ran work, sampled on a cadence (`probes.py`): the mean busy
  fraction of the granted CPUs, of all logical CPUs, the share of the run spent at or above the
  target, and a coarse timeline that shows where the idle stretches are;
* **decisions** the engine published for the run (`DECISION` events: join strategy, admission,
  adaptive staging, fleet sizing), summarized;
* **the learned store's traffic**: per namespace, how many reads the run made, how many found
  a value, and how many writes it made, plus the operator-feedback rows recorded. Run 1 of a
  query should miss and write; run 2 should hit. A namespace that is written and never read, or
  read and never hit, is a loop that does not close.

Run 1 in a fresh process starts from an empty in-process store. `--hub BACKEND:URI` points the
store somewhere durable instead, so a second process given the same one starts from what the
first learned: the cross-process half of the claim. Use `object_storage:file:///<dir>` on a
Ray image: its `sqlite3` cannot load in a process that has already loaded the system
`libstdc++`, and the hub then falls back to in-process with one warning.

`--stacks-ms` samples the driver's stack, which is what says what the driver was doing while
the fleet sat idle; `--config section.field=value` sets an engine option for the process.

    sh python benchmarks/cluster/adaptive/cycle.py --benchmark tpch --scale 100 \\
        --source /mnt/local_storage/tpch --runs 4 --mode single --stacks-ms 20 \\
        --hub object_storage:file:///mnt/local_storage/hub

Each run prints one `CYCLE-JSON {...}` line (read back with `anyscale job logs`) and a readable
summary line.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import json
import logging
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probes import ClusterSampler, Sampler, granted_cpus, summarize

import batcher as bt
from batcher.config import active_config, set_config
from envinfo import require_release_build
from sources import tables as src

_SUITES = {"tpch": "suites.standard.tpch", "tpcds": "suites.standard.tpcds"}


class LearningSpy:
    """Counts the learned store's reads, hits and writes, and the decisions, of each run."""

    def __init__(self) -> None:
        from batcher._internal import events
        from batcher.metadata.hub import MetadataHub
        from batcher.metadata.params import LearnedParams

        self.reads: Counter[str] = Counter()
        self.hits: Counter[str] = Counter()
        self.writes: Counter[str] = Counter()
        self.feedback_rows = 0
        self.decisions: list[dict] = []
        self.query_end: list[dict] = []

        def read(fn: Callable, found: Callable[[object], bool]) -> Callable:
            @functools.wraps(fn)
            def wrapper(store, namespace, *a, **kw):
                out = fn(store, namespace, *a, **kw)
                self.reads[namespace] += 1
                self.hits[namespace] += bool(found(out))
                return out

            return wrapper

        def write(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(store, namespace, *a, **kw):
                self.writes[namespace] += 1
                return fn(store, namespace, *a, **kw)

            return wrapper

        def record(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(hub, feedback):
                self.feedback_rows += 1
                return fn(hub, feedback)

            return wrapper

        LearnedParams.load = read(LearnedParams.load, bool)
        LearnedParams.load_keyed = read(LearnedParams.load_keyed, bool)
        LearnedParams.get_keyed = read(LearnedParams.get_keyed, lambda v: v is not None)
        LearnedParams.save = write(LearnedParams.save)
        LearnedParams.put_keyed = write(LearnedParams.put_keyed)
        LearnedParams.update_keyed = write(LearnedParams.update_keyed)
        MetadataHub.record = record(MetadataHub.record)
        events.subscribe(self._on_event)
        self._events = events
        # A staged (adaptive) run publishes no query events and no decisions; its stages are
        # visible only as DEBUG records on this logger.
        self.stages: list[str] = []
        spy = self

        class _Stages(logging.Handler):
            def emit(self, rec: logging.LogRecord) -> None:
                spy.stages.append(rec.getMessage()[:160])

        log = logging.getLogger("batcher.api.adaptive")
        log.setLevel(logging.DEBUG)
        log.addHandler(_Stages(logging.DEBUG))

    def _on_event(self, event) -> None:
        if event.kind == self._events.DECISION:
            f = event.fields
            self.decisions.append(
                {
                    "subsystem": f.get("subsystem"),
                    "category": f.get("category"),
                    "summary": str(f.get("summary", ""))[:240],
                }
            )
        elif event.kind == self._events.QUERY_END:
            f = dict(event.fields)
            prof = f.pop("profile", None)
            if isinstance(prof, dict):
                # The engine's own view of the run, to hold against the sampler's.
                f["engine"] = {
                    "distributed": prof.get("distributed"),
                    "spilled": prof.get("spilled"),
                    "cpu_utilization": prof.get("cpu_utilization"),
                    "ops": len(prof.get("ops") or ()),
                    "worker_ops": len(prof.get("worker_ops") or ()),
                    # What the workers ran each operator with: the threads they used, and
                    # the CPU they spent over the time the operator was running.
                    "workers": [
                        [o.get("kind"), o.get("threads"), o.get("elapsed_ms"), o.get("cpu_ms")]
                        for o in prof.get("worker_ops") or ()
                    ],
                }
            self.query_end.append(f)

    def take(self) -> dict:
        """What the run since the last `take` did, and reset for the next."""
        namespaces = sorted(set(self.reads) | set(self.writes))
        out = {
            "learned": {ns: [self.reads[ns], self.hits[ns], self.writes[ns]] for ns in namespaces},
            "feedback_rows": self.feedback_rows,
            "decisions": self.decisions,
            "query_end": self.query_end,
            "stages": self.stages,
        }
        self.reads, self.hits, self.writes = Counter(), Counter(), Counter()
        self.feedback_rows, self.decisions, self.query_end, self.stages = 0, [], [], []
        return out


class DriverStacks:
    """What the driver's main thread was doing, sampled on a side thread while a query ran.

    A fleet idle while the query is still running is waiting on the driver, and nothing the
    workers report says on what. Each sample names the innermost Batcher frame on the main
    thread and the call it was in (a `ray.get`, a sleep, an engine call), so the idle stretches
    of the CPU timeline can be lined up against the driver's own.
    """

    def __init__(self, interval_s: float, depth: int = 3) -> None:
        self._interval = interval_s
        self._depth = depth
        self._main = threading.main_thread().ident
        self._stop = threading.Event()
        self._samples: list[tuple[float, str]] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cycle-stacks", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            frame = sys._current_frames().get(self._main)
            if frame is not None:
                self._samples.append((time.perf_counter(), _label(frame, self._depth)))

    def stop(self, t0: float, wall: float, buckets: int = 20) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        counts = Counter(label for _, label in self._samples)
        top = [[label, round(n * self._interval, 2)] for label, n in counts.most_common(8)]
        width = wall / buckets or 1.0
        by_bucket: list[Counter[str]] = [Counter() for _ in range(buckets)]
        for t, label in self._samples:
            by_bucket[min(buckets - 1, max(0, int((t - t0) / width)))][label] += 1
        timeline = [c.most_common(1)[0][0] if c else "" for c in by_bucket]
        return {"top": top, "timeline": timeline}


def _label(frame, depth: int = 3) -> str:
    """The innermost `depth` Batcher frames, outermost first, then the innermost call."""
    leaf = f"{Path(frame.f_code.co_filename).stem}.{frame.f_code.co_name}"
    names: list[str] = []
    while frame is not None and len(names) < depth:
        mod = frame.f_globals.get("__name__", "")
        if mod.startswith("batcher."):
            names.append(f"{mod[8:]}:{frame.f_code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(reversed(names)) + f" > {leaf}" if names else leaf


def _bind_batcher(args: argparse.Namespace) -> Callable[[str], object]:
    """A runner for SQL over the suite's Parquet, collected in the requested mode."""
    uris = src.table_uris(args.benchmark, args.scale, args.source)
    renames = src.scan_rename(args.benchmark, uris)
    sess = bt.Session()
    for name, uri in uris.items():
        ds = bt.read.parquet(uri)
        sess.register(name, ds.rename(renames[name]) if renames.get(name) else ds)
    kw: dict = {}
    if args.mode == "single":
        kw["distributed"] = False
    elif args.mode == "distributed":
        kw["distributed"] = True
        if args.num_workers:
            kw["num_workers"] = args.num_workers
    return lambda sql: sess.sql(sql).collect(**kw)


def _bind_duckdb(args: argparse.Namespace) -> Callable[[str], object]:
    from engines.duckdb import DuckDBEngine

    uris = src.table_uris(args.benchmark, args.scale, args.source)
    return DuckDBEngine().sql_runner_scan(uris, src.scan_rename(args.benchmark, uris))


def _use_hub(spec: str) -> None:
    """Point the learned store at `spec`: `in_process`, or `BACKEND:URI` to persist it."""
    if spec == "in_process":
        return
    backend, _, uri = spec.partition(":")
    cfg = active_config()
    set_config(
        cfg.replace(metadata=dataclasses.replace(cfg.metadata, backend=backend, uri=uri or None))
    )


def _apply_config(settings: list[str]) -> None:
    """Set each `section.field=value` on the active config, typed like the field it replaces."""
    cfg = active_config()
    for setting in settings:
        path, raw = setting.split("=", 1)
        section, name = path.split(".")
        sub = getattr(cfg, section)
        value = type(getattr(sub, name))(raw)
        cfg = cfg.replace(**{section: dataclasses.replace(sub, **{name: value})})
    set_config(cfg)


def _engine_width() -> dict:
    from batcher._internal.hardware.engine.detected import engine_hardware

    hw = engine_hardware()
    return {
        "logical": hw.get("logical_cores"),
        "physical": hw.get("physical_cores"),
        "compute_threads": hw.get("compute_threads"),
        "granted": granted_cpus()[0],
    }


def _print_logger(name: str) -> None:
    """Print `name`'s INFO records as ``CYCLE-LOG`` lines, so a job log keeps them in order."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("CYCLE-LOG %(created).3f %(name)s %(message)s"))
    handler.setLevel(logging.INFO)
    log = logging.getLogger(name)
    log.setLevel(min(log.level or logging.INFO, logging.INFO))
    log.addHandler(handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", choices=sorted(_SUITES), default="tpch")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--source", default=None, help="Parquet base, as run.py --scan --source")
    p.add_argument("--queries", default="", help="comma-separated names; empty runs all")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--mode", choices=("single", "distributed", "auto"), default="auto")
    p.add_argument(
        "--num-workers", type=int, default=0, help="distributed only; 0 = engine's choice"
    )
    p.add_argument("--engine", choices=("batcher", "duckdb"), default="batcher")
    p.add_argument("--hub", default="in_process", help="in_process, or BACKEND:URI to persist")
    p.add_argument("--label", default="", help="tag every record, e.g. the process's role")
    p.add_argument("--interval-ms", type=float, default=200.0)
    p.add_argument("--target", type=float, default=0.85)
    p.add_argument("--stacks-ms", type=float, default=0.0, help="sample the driver's stack")
    p.add_argument("--stack-depth", type=int, default=3, help="Batcher frames in a sample")
    p.add_argument("--config", action="append", default=[], help="section.field=value")
    p.add_argument("--log", action="append", default=[], help="print a logger at INFO, e.g. dist")
    args = p.parse_args()
    if args.engine == "batcher":
        require_release_build()  # a dev-profile engine's busy share says nothing about release
    for name in args.log:
        _print_logger(f"batcher.{name}")

    if args.mode != "single" and args.engine == "batcher":
        import ray

        ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False)
    cluster = args.mode == "distributed"
    _use_hub(args.hub)
    _apply_config(args.config)
    spy = LearningSpy() if args.engine == "batcher" else None
    run = _bind_batcher(args) if args.engine == "batcher" else _bind_duckdb(args)
    sampler = (
        ClusterSampler(args.interval_ms / 1000) if cluster else Sampler(args.interval_ms / 1000)
    )
    queries = importlib.import_module(_SUITES[args.benchmark]).QUERIES
    names = [
        n if n in queries else f"{args.benchmark}-{n}" for n in args.queries.split(",") if n
    ] or list(queries)
    unknown = [n for n in names if n not in queries]
    if unknown:
        raise SystemExit(f"unknown queries {unknown}")
    stacks = DriverStacks(args.stacks_ms / 1000, args.stack_depth) if args.stacks_ms else None
    width = _engine_width()
    env = {"width": width, "versions": bt.versions(), **vars(args)}
    print(f"CYCLE-ENV {json.dumps(env, default=str)}", flush=True)

    for name in names:
        for i in range(1, args.runs + 1):
            _run_once(args, name, i, queries[name], run, sampler, stacks, spy, cluster)


def _run_once(args, name, i, sql, run, sampler, stacks, spy, cluster: bool) -> None:
    """Run `sql` once under the samplers and print its record and its summary line."""
    if spy is not None:
        spy.take()  # drop anything a previous query left behind
    sampler.start()
    t0 = time.perf_counter()
    if stacks is not None:
        stacks.start()
    error = None
    try:
        out = run(sql)
        rows = getattr(out, "num_rows", None)
    except Exception as exc:  # a failed query is a result here, not the end of the run
        error, rows = f"{type(exc).__name__}: {exc}"[:400], None
    wall = time.perf_counter() - t0
    driver = stacks.stop(t0, wall) if stacks is not None else None
    series = sampler.stop() if cluster else [sampler.stop()]
    cpu = summarize(series, args.target)
    record = {
        "label": args.label,
        "engine": args.engine,
        "mode": args.mode,
        "query": name,
        "run": i,
        "wall_s": round(wall, 4),
        "rows": rows,
        "error": error,
        "cpu": cpu,
        "driver": driver,
        **(spy.take() if spy is not None else {}),
    }
    print(f"CYCLE-JSON {json.dumps(record, default=str)}", flush=True)
    busy = cpu["granted_busy"]
    print(
        f"{args.label or args.engine} {name} run {i}: {wall:7.2f}s "
        f"busy {busy if busy is None else round(100 * busy)}% of granted, "
        f"{round(100 * (cpu['at_target'] or 0))}% of run at >= {args.target:.0%}, "
        f"timeline {cpu['timeline']}" + (f" ERROR {error}" if error else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
