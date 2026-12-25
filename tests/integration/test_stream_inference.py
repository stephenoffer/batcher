"""The streaming heterogeneous inference pipeline equals the single-node result.

A CPU preprocess `map_batches` feeding a load-once inference `map_batches` is split
into two overlapped stages that hand off over Arrow Flight. Per the mergeable /
single-node-fallback invariant, the overlapped distributed result MUST equal both the
single-node run and the non-overlapped distributed map.
"""

from __future__ import annotations

import contextlib
import sys

import pytest

import batcher as bt
from batcher.config import Config, DistributedConfig, config_context

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

import ray  # noqa: E402

ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])


def _double(batch):
    d = batch.to_pydict()
    d["x2"] = [v * 2 for v in d["x"]]
    return d


class _AddOne:
    """A load-once class UDF — the inference stage's own resource class."""

    def __call__(self, batch):
        d = batch.to_pydict()
        d["y"] = [v + 1 for v in d["x2"]]
        return d


def _postprocess(batch):
    d = batch.to_pydict()
    d["z"] = [v + 100 for v in d["y"]]
    return d


def _streaming():
    return config_context(Config().replace(distributed=DistributedConfig(stream_inference=True)))


def _non_overlapped():
    """Pin the pre-overlap scheduling explicitly.

    `stream_inference` defaults to True, so a test that wants the non-overlapped map as a
    *comparison baseline* must ask for it — relying on the default would compare the
    streamed path against itself and assert nothing.
    """
    return config_context(Config().replace(distributed=DistributedConfig(stream_inference=False)))


def test_streaming_pipeline_equals_single_node():
    out = bt.from_pydict({"id": list(range(200)), "x": list(range(200))})
    out = out.map_batches(_double).map_batches(_AddOne)
    single = out.collect().sort_by("id").to_pydict()
    with _streaming():
        dist = out.collect(distributed=True, num_workers=2).sort_by("id").to_pydict()
    assert single == dist
    assert dist["y"] == [i * 2 + 1 for i in range(200)]


def test_streaming_three_stage_equals_single_node():
    # CPU preprocess → load-once inference → CPU postprocess: the producer is the CPU
    # prefix, the consumer runs inference AND postprocess. Result must still match.
    out = bt.from_pydict({"id": list(range(180)), "x": list(range(180))})
    out = out.map_batches(_double).map_batches(_AddOne).map_batches(_postprocess)
    single = out.collect().sort_by("id").to_pydict()
    with _streaming():
        dist = out.collect(distributed=True, num_workers=3).sort_by("id").to_pydict()
    assert single == dist
    assert dist["z"] == [i * 2 + 1 + 100 for i in range(180)]


def test_streaming_pipeline_equals_non_overlapped_map():
    out = bt.from_pydict({"id": list(range(150)), "x": list(range(150))})
    out = out.map_batches(_double).map_batches(_AddOne)
    with _non_overlapped():
        plain = out.collect(distributed=True, num_workers=3).sort_by("id").to_pydict()
    with _streaming():
        streamed = out.collect(distributed=True, num_workers=3).sort_by("id").to_pydict()
    assert plain == streamed


def test_stream_inference_is_on_by_default():
    # The overlap is the out-of-the-box behaviour, not an opt-in: a user who never touches
    # config still gets the CPU stage running ahead of the GPU stage. Pinned because the
    # value of this default is the whole point — a silent revert to False would cost every
    # batch-inference pipeline its GPU utilization with nothing turning red.
    assert DistributedConfig().stream_inference is True


def test_streaming_pipeline_empty_input():
    out = bt.from_pydict({"id": [], "x": []})
    out = out.map_batches(_double).map_batches(_AddOne)
    with _streaming():
        dist = out.collect(distributed=True, num_workers=2).to_pydict()
    assert dist.get("y", []) == []


def test_production_window_bounds_producer_memory():
    # Drive many morsels per partition through one producer with a small credit window
    # and assert the producer never retained more than `credits` published morsels —
    # the production-window memory bound, independent of partition size.
    from batcher.config import Config, DistributedConfig, FlowControlConfig
    from batcher.dist.executors.partition_io import partition_descriptors
    from batcher.dist.executors.plan_analysis import split_into_resource_stages
    from batcher.dist.executors.ray_runtime import _ensure_ray
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor
    from batcher.io.source import InMemorySource

    credits = 2
    cfg = Config().replace(
        distributed=DistributedConfig(stream_inference=True),
        flow_control=FlowControlConfig(default_credits=credits),
    )
    with config_context(cfg):
        ds = bt.from_pydict({"id": list(range(120)), "x": list(range(120))})
        plan = ds.map_batches(_double).map_batches(_AddOne)._plan
        cpu_stage, gpu_stage = split_into_resource_stages(plan)
        _ensure_ray(1)
        from batcher.dist.executors.map import _MapActor

        # Force many small morsels (one row each) so a 120-row partition is 120 morsels.
        src = InMemorySource([_one_row(i) for i in range(120)])
        partitions = partition_descriptors(src, 1)
        producer = ProducerActor.remote(cpu_stage.sub_plan, credits)
        consumer = _MapActor.remote(gpu_stage.sub_plan)
        try:
            results = run_streamed([[producer], [consumer]], partitions, new_plan_id(), credits)
            peak = ray.get(producer.peak_retained.remote())
        finally:
            ray.kill(producer)
            ray.kill(consumer)
        assert 0 < peak <= credits  # never held more than the credit window
        # Every morsel landed (120 rows, computed correctly), independent of the window.
        ys = sorted(
            v for _k, out in results.items() if out for b in out for v in b.to_pydict()["y"]
        )
        assert ys == [i * 2 + 1 for i in range(120)]


def _one_row(i: int):
    import pyarrow as pa

    return pa.RecordBatch.from_pydict({"id": [i], "x": [i]})


def _preempted() -> None:
    """End this actor's process the way a reclaimed node does: without raising anything.

    Ray reports that as `ActorDiedError`, which recovery replays. Raising instead is not a
    preemption but a stage failing on its own, and the scheduler deliberately does not replay
    that (`_recoverable`): it would re-run the morsel, side effects and all, onto a fresh
    actor `recovery_max_attempts` times before failing the same way.
    """
    import os

    os._exit(1)


@ray.remote
class _DyingConsumer:
    """A consumer stand-in that dies on its first fetch — simulates a preempted GPU node.

    The recovery loop must replace it with a spawned consumer and re-dispatch the morsel
    (which is still on the producer's Flight server), losing no data.
    """

    def run_split(self, addr, ticket):
        _preempted()

    def gpu_stats(self):
        return None


@ray.remote
class _FailingConsumer:
    """A consumer whose call raises: a deterministic stage bug, which no replay can fix."""

    def run_split(self, addr, ticket):
        raise RuntimeError("a deterministic stage bug")

    def gpu_stats(self):
        return None


@ray.remote
class _DyingProducer:
    """A producer stand-in whose partition open fails — simulates a preempted CPU node.

    The recovery loop must re-queue the whole partition onto a spawned producer and
    reproduce every `(pidx, seq)` morsel deterministically.
    """

    def addr(self):
        return "dead"

    def open(self, partition):
        _preempted()

    def publish_next(self, ticket):
        return False

    def release(self, ticket):
        return None

    def peak_retained(self):
        return 0


def _stage_setup(rows: int, credits: int):
    from batcher.config import Config, DistributedConfig, FlowControlConfig
    from batcher.dist.executors.partition_io import partition_descriptors
    from batcher.dist.executors.plan_analysis import split_into_resource_stages
    from batcher.dist.executors.ray_runtime import _ensure_ray
    from batcher.io.source import InMemorySource

    cfg = Config().replace(
        distributed=DistributedConfig(stream_inference=True),
        flow_control=FlowControlConfig(default_credits=credits),
    )
    ctx = config_context(cfg)
    ctx.__enter__()
    ds = bt.from_pydict({"id": list(range(rows)), "x": list(range(rows))})
    plan = ds.map_batches(_double).map_batches(_AddOne)._plan
    cpu_stage, gpu_stage = split_into_resource_stages(plan)
    _ensure_ray(1)
    src = InMemorySource([_one_row(i) for i in range(rows)])
    partitions = partition_descriptors(src, 1)
    return ctx, cpu_stage, gpu_stage, partitions


def _collect_ys(results) -> list[int]:
    return sorted(v for _k, out in results.items() if out for b in out for v in b.to_pydict()["y"])


def test_streamed_recovers_from_consumer_preemption():
    # A consumer lost mid-stream: its morsel is re-dispatched to a spawned replacement,
    # so every row still lands with the correct value.
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor

    rows, credits = 40, 2
    ctx, cpu_stage, gpu_stage, partitions = _stage_setup(rows, credits)
    # Imported after the setup call, which is what runs `_ensure_ray`: that rebinds
    # `map._MapActor` to the Ray-wrapped class, and a `from ... import` taken before it
    # binds the bare one, whose `.remote` does not exist. `pipeline/driver.py` imports it
    # in this order for the same reason.
    from batcher.dist.executors.map import _MapActor

    producer = ProducerActor.remote(cpu_stage.sub_plan, credits)
    dying = _DyingConsumer.remote()
    alive = {producer, dying}

    def spawn_consumer():
        a = _MapActor.remote(gpu_stage.sub_plan)
        alive.add(a)
        return a

    def spawn_producer():
        a = ProducerActor.remote(cpu_stage.sub_plan, credits)
        alive.add(a)
        return a

    try:
        results = run_streamed(
            [[producer], [dying]],
            partitions,
            new_plan_id(),
            credits,
            spawn=[spawn_producer, spawn_consumer],
            alive=alive,
        )
        assert _collect_ys(results) == [i * 2 + 1 for i in range(rows)]
    finally:
        for actor in alive:
            with contextlib.suppress(Exception):
                ray.kill(actor)
        ctx.__exit__(None, None, None)


def test_a_consumer_that_raises_fails_with_its_own_error_and_is_not_replayed():
    """The other half of the preemption tests: a raise is a bug, not a lost node."""
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor

    rows, credits = 40, 2
    ctx, cpu_stage, _gpu_stage, partitions = _stage_setup(rows, credits)
    producer = ProducerActor.remote(cpu_stage.sub_plan, credits)
    failing = _FailingConsumer.remote()
    spawned = []

    def spawn_consumer():
        spawned.append(None)
        return _FailingConsumer.remote()

    try:
        with pytest.raises(RuntimeError, match="a deterministic stage bug"):
            run_streamed(
                [[producer], [failing]],
                partitions,
                new_plan_id(),
                credits,
                spawn=[lambda: ProducerActor.remote(cpu_stage.sub_plan, credits), spawn_consumer],
                alive={producer, failing},
            )
        assert spawned == [], "a deterministic failure was replayed onto a fresh consumer"
    finally:
        for actor in (producer, failing):
            with contextlib.suppress(Exception):
                ray.kill(actor)
        ctx.__exit__(None, None, None)


def test_streamed_recovers_from_producer_preemption():
    # A producer lost while opening its partition: the whole partition re-runs on a
    # spawned replacement and reproduces every morsel deterministically.
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor

    rows, credits = 40, 2
    ctx, cpu_stage, gpu_stage, partitions = _stage_setup(rows, credits)
    # Imported after the setup call, which is what runs `_ensure_ray`: that rebinds
    # `map._MapActor` to the Ray-wrapped class, and a `from ... import` taken before it
    # binds the bare one, whose `.remote` does not exist. `pipeline/driver.py` imports it
    # in this order for the same reason.
    from batcher.dist.executors.map import _MapActor

    dying = _DyingProducer.remote()
    consumer = _MapActor.remote(gpu_stage.sub_plan)
    alive = {dying, consumer}

    def spawn_consumer():
        a = _MapActor.remote(gpu_stage.sub_plan)
        alive.add(a)
        return a

    def spawn_producer():
        a = ProducerActor.remote(cpu_stage.sub_plan, credits)
        alive.add(a)
        return a

    try:
        results = run_streamed(
            [[dying], [consumer]],
            partitions,
            new_plan_id(),
            credits,
            spawn=[spawn_producer, spawn_consumer],
            alive=alive,
        )
        assert _collect_ys(results) == [i * 2 + 1 for i in range(rows)]
    finally:
        for actor in alive:
            with contextlib.suppress(Exception):
                ray.kill(actor)
        ctx.__exit__(None, None, None)


@ray.remote
class _KillsItsUpstream:
    """A real consumer, except that its first call finds the producer it reads from dead."""

    def __init__(self, plan, victim) -> None:
        self._plan, self._victim = plan, victim

    def run_split(self, addr, ticket):
        import time

        from batcher import core
        from batcher.carbonite.transfer.lifecycle import process_client
        from batcher.io.source import InMemorySource

        if self._victim is not None:
            ray.kill(self._victim)
            self._victim = None
            time.sleep(1.0)  # the kill is asynchronous; let its Flight server go
        rows = process_client().fetch(addr, str(ticket), required=True)
        return core.execute_with_udfs(self._plan, [InMemorySource(rows)])

    def gpu_stats(self):
        return None


def test_streamed_recovers_a_producer_that_dies_with_nothing_in_flight():
    """Every morsel is published, so the loss shows only as the reader's failed fetch."""
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor

    rows, credits = 6, 16
    ctx, cpu_stage, gpu_stage, partitions = _stage_setup(rows, credits)
    producer = ProducerActor.remote(cpu_stage.sub_plan, credits)
    consumer = _KillsItsUpstream.remote(gpu_stage.sub_plan, producer)
    alive = {producer, consumer}
    spawned: list[str] = []

    def spawn(name, make):
        def _spawn():
            spawned.append(name)
            return make()

        return _spawn

    try:
        results = run_streamed(
            [[producer], [consumer]],
            partitions,
            new_plan_id(),
            credits,
            spawn=[
                spawn("producer", lambda: ProducerActor.remote(cpu_stage.sub_plan, credits)),
                spawn("consumer", lambda: _KillsItsUpstream.remote(gpu_stage.sub_plan, None)),
            ],
            alive=alive,
        )
        assert _collect_ys(results) == [i * 2 + 1 for i in range(rows)]
        assert spawned == ["producer"]
    finally:
        for actor in alive:
            with contextlib.suppress(Exception):
                ray.kill(actor)
        ctx.__exit__(None, None, None)


class _Rerank:
    """A second load-once model, so a chain has two pool stages rather than one.

    Its own class, not a second instance of `_AddOne`: the split gives every pool-class stage
    its own pool, and a chain of two models is the shape that used to put both in one actor —
    where they shared a device and took turns instead of overlapping.
    """

    def __call__(self, batch):
        d = batch.to_pydict()
        d["r"] = [v * 10 for v in d["y"]]
        return d


def test_two_models_and_a_postprocess_run_as_four_stages():
    """CPU → model → model → CPU: four pools, and the same rows as one machine computes.

    The old single cut made this two stages — a CPU producer and one actor holding both
    models *and* the postprocess. The result was already correct then; what it was not was
    overlapped, and the sizing of the two models was one number.
    """
    from batcher.dist.executors.plan_analysis import split_into_resource_stages

    out = bt.from_pydict({"id": list(range(160)), "x": list(range(160))})
    out = out.map_batches(_double).map_batches(_AddOne)
    out = out.map_batches(_Rerank).map_batches(_postprocess)
    stages = split_into_resource_stages(out._plan)
    assert [s.wants_pool for s in stages] == [False, True, True, False]

    single = out.collect().sort_by("id").to_pydict()
    with _streaming():
        dist = out.collect(distributed=True, num_workers=3).sort_by("id").to_pydict()
    assert single == dist
    assert dist["r"] == [(i * 2 + 1) * 10 for i in range(160)]
    assert dist["z"] == [i * 2 + 1 + 100 for i in range(160)]


def test_a_relay_stage_recovers_from_preemption():
    """A middle stage lost mid-morsel: its input is still held below, so it replays there.

    This is the property the "hold a morsel until its subtree is done" rule buys. Without it
    the relay's input would already have been released and the only repair left would be
    re-reading the whole partition — and worse, a replay that produced *new* morsel paths
    would leave the results it had already recorded behind as duplicates.
    """
    from batcher.dist.flight_worker import new_plan_id
    from batcher.dist.streaming.pipeline import run_streamed
    from batcher.dist.streaming.producers import ProducerActor
    from batcher.dist.streaming.relay import RelayActor

    rows, credits = 40, 2
    ctx, stages, partitions = _three_stage_setup(rows, credits)
    # Imported after the setup call, which is what runs `_ensure_ray`: that rebinds
    # `map._MapActor` to the Ray-wrapped class, and a `from ... import` taken before it
    # binds the bare one, whose `.remote` does not exist. `pipeline/driver.py` imports it
    # in this order for the same reason.
    from batcher.dist.executors.map import _MapActor

    cpu_stage, mid_stage, top_stage = stages
    producer = ProducerActor.remote(cpu_stage.sub_plan, credits)
    dying = _DyingRelay.remote()
    consumer = _MapActor.remote(top_stage.sub_plan)
    alive = {producer, dying, consumer}

    def spawn_relay():
        a = RelayActor.remote(mid_stage.sub_plan, credits, 0)
        alive.add(a)
        return a

    try:
        results = run_streamed(
            [[producer], [dying], [consumer]],
            partitions,
            new_plan_id(),
            credits,
            spawn=[None, spawn_relay, None],
            alive=alive,
        )
        got = sorted(
            v for _k, out in results.items() if out for b in out for v in b.to_pydict()["r"]
        )
        assert got == [(i * 2 + 1) * 10 for i in range(rows)]
    finally:
        for actor in alive:
            with contextlib.suppress(Exception):
                ray.kill(actor)
        ctx.__exit__(None, None, None)


@ray.remote
class _DyingRelay:
    """A middle stage that dies on its first fetch — a preempted relay node."""

    def addr(self):
        return "dead"

    def consume(self, up_addr, up_ticket, plan_id, stage_id, morsel):
        _preempted()

    def release(self, ticket):
        return None

    def node_host(self):
        return "dead"

    def gpu_stats(self):
        return None


def _three_stage_setup(rows: int, credits: int):
    from batcher.config import Config, DistributedConfig, FlowControlConfig
    from batcher.dist.executors.partition_io import partition_descriptors
    from batcher.dist.executors.plan_analysis import split_into_resource_stages
    from batcher.dist.executors.ray_runtime import _ensure_ray
    from batcher.io.source import InMemorySource

    cfg = Config().replace(
        distributed=DistributedConfig(stream_inference=True),
        flow_control=FlowControlConfig(default_credits=credits),
    )
    ctx = config_context(cfg)
    ctx.__enter__()
    ds = bt.from_pydict({"id": list(range(rows)), "x": list(range(rows))})
    plan = ds.map_batches(_double).map_batches(_AddOne).map_batches(_Rerank)._plan
    stages = split_into_resource_stages(plan)
    _ensure_ray(1)
    src = InMemorySource([_one_row(i) for i in range(rows)])
    return ctx, stages, partition_descriptors(src, 1)
