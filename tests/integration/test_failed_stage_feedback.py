"""A distributed stage that fails teaches nothing (audit F5).

Each stage's workers measure the sub-plans they finish, and the driver records those
measurements into the hub. When the stage fails, the finished sub-plans are the survivors:
the reducer that ran out of memory left no measurement. Recording them fits the memory and
cost models below exactly the shapes that fail, so a failed stage counts only as failure
evidence.

Every test here fails a stage after its workers have measured something. A Flight stage
fails once its reduce has returned, because the join and window map phases measure nothing,
so failing any earlier would leave nothing to withhold. A disk stage fails at its reduce
barrier, after the map tasks have reported. The Flight stages run on a reused
fleet, whose workers keep what they measured until the next drain, so they are also checked
for draining what they do not learn. Each has a control: the same stage, left to finish,
does teach the hub. What the fleet does with a failed query's reports that arrive after the
drain (`MetricsBuffer`) is covered by `tests/unit/test_flight_worker_metering.py`, because a
test here cannot hold a task in a worker's queue on cue.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _ray_cluster import op_stats_all_classes
from batcher import Config, config_context
from batcher._internal.errors import MemoryBudgetExceededError

pytest.importorskip("ray", reason="distributed path requires ray")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

_WORKERS = 2
_STAGES = ("aggregate", "global window", "join", "sort", "window")


@pytest.fixture(autouse=True)
def _isolate_metadata_hub():
    """Reset the process-wide hub so an earlier test's stats can't satisfy an assertion."""
    from batcher.core import reset_default_hub

    reset_default_hub()
    yield
    reset_default_hub()


@pytest.fixture(scope="module")
def files(cluster_scratch) -> Path:
    """The source as four Parquet files every worker node can read, so a stage has splits."""
    directory = cluster_scratch("failed_stage")
    for part in range(4):
        rows = range(part * 1024, (part + 1) * 1024)
        table = pa.table(
            {
                "k": [i % 32 for i in rows],
                "g": [i % 7 for i in rows],
                "v": [float(i % 101) for i in rows],
            }
        )
        pq.write_table(table, directory / f"p{part}.parquet")
    return directory


def _learned() -> int:
    """How many operator measurements the hub holds, across every machine class."""
    return sum(len(rows) for rows in op_stats_all_classes().values())


def _dim() -> bt.Dataset:
    return bt.from_arrow(pa.table({"k": list(range(32)), "label": [f"L{i}" for i in range(32)]}))


def _shuffled() -> Config:
    """A config that routes a join through the co-partition shuffle rather than a broadcast."""
    base = Config()
    return dataclasses.replace(
        base, optimizer=dataclasses.replace(base.optimizer, broadcast_max_bytes=1)
    )


def _run(stage: str, transport: str, files: Path) -> pa.Table:
    """Run the query whose distributed plan is the named stage.

    A global window reads the files, because it is ordered over the splits of a real source.
    The rest read the same rows from memory: over the files, a join is answered by a route
    that never reaches the shuffle these tests fail.
    """
    if stage == "global window":
        ds = bt.read.parquet(str(files))
    else:
        ds = bt.from_arrow(pq.read_table(files))
    if stage == "join":
        with config_context(_shuffled()):
            return ds.join(_dim(), on="k").collect(
                distributed=True, num_workers=_WORKERS, transport=transport
            )
    query = {
        "sort": lambda: ds.sort("v"),
        "aggregate": lambda: ds.group_by("k").agg(s=bt.col("v").sum()),
        "window": lambda: ds.with_columns(s=bt.col("v").sum().over("g")),
        "global window": lambda: ds.window(order_by=["v"], functions={"r": "row_number"}),
    }[stage]()
    return query.collect(distributed=True, num_workers=_WORKERS, transport=transport)


def _spy_drains(monkeypatch) -> list[tuple[object, int]]:
    """Record `(hub, documents)` for every Flight drain, still recording what each records."""
    from batcher.dist.executors.ray_runtime import metering

    drains: list[tuple[object, int]] = []
    real = metering.record_worker_metrics

    def spy(hub, documents, metrics_out=None):
        documents = list(documents)
        drains.append((hub, len(documents)))
        real(hub, documents, metrics_out)

    monkeypatch.setattr(metering, "record_worker_metrics", spy)
    return drains


# --- Flight ------------------------------------------------------------------------------------

#: The driver-side function each Flight stage runs its reduce through.
_FLIGHT_REDUCE = {
    "sort": ("batcher.dist.flight_sort", ("_sort_reduce_with_recovery",)),
    "aggregate": (
        "batcher.dist.flight_aggregate",
        ("_reduce_with_recovery", "_tree_reduce_with_recovery"),
    ),
    "window": ("batcher.dist.flight_window", ("_window_reduce_with_recovery",)),
    "join": ("batcher.dist.flight_join", ("_join_reduce_with_recovery",)),
    "global window": ("batcher.dist.global_window.flight", ("_window_reduce_with_recovery",)),
}


def _fail_after(reached: list[str], where: str, real):
    """`real`, run to completion, then an out-of-memory error: the reducers have measured."""

    def run_then_fail(*args, **kwargs):
        real(*args, **kwargs)
        reached.append(where)
        raise MemoryBudgetExceededError(f"injected: the stage failed after {where}")

    return run_then_fail


@pytest.mark.parametrize("stage", _STAGES)
def test_a_failed_flight_stage_drains_its_workers_and_learns_nothing(stage, files, monkeypatch):
    module_name, reducers = _FLIGHT_REDUCE[stage]
    module = importlib.import_module(module_name)
    reached: list[str] = []
    for name in reducers:
        monkeypatch.setattr(module, name, _fail_after(reached, name, getattr(module, name)))
    drains = _spy_drains(monkeypatch)
    with pytest.raises(MemoryBudgetExceededError):
        _run(stage, "flight", files)
    assert reached, f"the {stage} stage never ran its reduce, so nothing was tested"
    assert drains, f"the failed {stage} stage left its workers' measurements on the fleet"
    assert sum(n for _hub, n in drains) > 0, "the workers measured nothing to withhold"
    assert all(hub is None for hub, _n in drains), "a failed stage's survivors were learned"
    assert _learned() == 0


@pytest.mark.parametrize("stage", _STAGES)
def test_a_flight_stage_that_finishes_is_learned(stage, files, monkeypatch):
    """The control: the same stage, left to finish, does teach the hub."""
    drains = _spy_drains(monkeypatch)
    assert _run(stage, "flight", files).num_rows > 0
    assert any(hub is not None and n > 0 for hub, n in drains)
    assert _learned() > 0


def test_a_declined_broadcast_leaves_nothing_for_the_shuffle_to_learn(files, monkeypatch):
    """The shuffle that replaces a declined broadcast learns its own reduce and nothing else.

    A broadcast probe raises `BroadcastOutputTooLarge` inside a worker, where a test cannot
    patch, and the driver's barrier raises it as soon as one probe has, with the others still
    running or queued. So the decline is raised here once the first probe has finished.
    Each probe reported all 32 build rows; the co-partition reduce that replaces them splits
    the 32 keys across its reducers. Without the drain on decline, the shuffle drained the
    probes' documents from the reused fleet and recorded them as its own: 96 build rows for
    a 32-row dimension.
    """
    import ray

    from batcher.dist import flight_broadcast
    from batcher.dist.flight_broadcast import BroadcastOutputTooLarge

    declined: list[int] = []

    def declining_barrier(n, launch, *, workers, **_kwargs):
        """The probes' gather, declining as soon as one has finished; the rest are cancelled."""
        refs = [launch(i % workers, i) for i in range(n)]
        _done, rest = ray.wait(refs, num_returns=1)
        for ref in rest:
            ray.cancel(ref)
        declined.append(n)
        raise BroadcastOutputTooLarge("injected: a probe's output outgrew its node")

    monkeypatch.setattr(flight_broadcast, "map_barrier", declining_barrier)
    got = (
        bt.from_arrow(pq.read_table(files))
        .join(_dim(), on="k")
        .collect(distributed=True, num_workers=_WORKERS, transport="flight")
    )
    assert declined, "the join never tried the broadcast, so nothing was declined"
    assert got.num_rows == 4096
    rows = op_stats_all_classes().get("hash_join", [])
    assert sum(r["n_build"] for r in rows) == 32, "the declined probes' rows were learned"


# --- disk shuffle ------------------------------------------------------------------------------

#: Per disk-shuffle stage: the module that records its workers' measurements, and how many
#: phases report them.
_DISK = {
    "sort": ("executors.sort", 2),
    "aggregate": ("executors.aggregate", 1),
    "window": ("executors.keyed_shuffle", 2),
    "global window": ("global_window.disk", 2),
}


def _fail_the_reduce_barrier(monkeypatch) -> list[int]:
    """Make the reduce barrier of a disk stage run out of memory, after its mappers reported.

    Every disk stage gathers its reducers with `gather_with_backups`, handing it its own
    `_reduce_for` to relaunch a straggler, and imports the gather at call time. The remote
    tasks themselves cannot be patched: Ray's start-up rebinds them on their modules.
    """
    import ray

    from batcher.carbonite import resilience

    real = resilience.gather_with_backups
    reached: list[int] = []

    def gather(refs, relaunch, *args, **kwargs):
        if getattr(relaunch, "__name__", "") != "_reduce_for":
            return real(refs, relaunch, *args, **kwargs)
        reached.append(len(refs))
        for ref in refs:  # launched already; nothing will read what they return
            ray.cancel(ref)
        raise MemoryBudgetExceededError("injected: a reducer did not fit")

    monkeypatch.setattr(resilience, "gather_with_backups", gather)
    return reached


@pytest.mark.parametrize("stage", sorted(_DISK))
def test_a_failed_disk_stage_learns_nothing_from_its_mappers(stage, files, monkeypatch):
    reached = _fail_the_reduce_barrier(monkeypatch)
    with pytest.raises(MemoryBudgetExceededError):
        _run(stage, "disk", files)
    assert reached, f"the {stage} stage never reached its reduce, so nothing was tested"
    assert _learned() == 0, "the mappers of a failed stage were learned as samples"


@pytest.mark.parametrize("stage", sorted(_DISK))
def test_a_disk_stage_that_finishes_records_every_phase(stage, files, monkeypatch):
    """The control: a stage whose reduce finished still records its mappers, now afterwards."""
    recorder, phases = _DISK[stage]
    module = importlib.import_module(f"batcher.dist.{recorder}")
    real = module.record_worker_metrics
    recorded: list[int] = []

    def spy(hub, documents, metrics_out=None):
        documents = list(documents)
        recorded.append(len(documents))
        real(hub, documents, metrics_out)

    monkeypatch.setattr(module, "record_worker_metrics", spy)
    assert _run(stage, "disk", files).num_rows > 0
    assert len(recorded) == phases and all(recorded), recorded
    assert _learned() > 0
