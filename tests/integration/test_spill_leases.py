"""A spilled bucket's memory stays reserved for as long as its consumer is using it.

Reading a bucket back is the one step of spilling that can undo it: the state went to disk
because it did not fit, and pulling it in again puts it back. Each out-of-core breaker
reserves a bucket's resident size against the process pool while it reads the bucket. The
reservation was released the moment the read returned, so the combine, sort, window or join
over the bucket, the step that needs the memory, ran with the pool showing none of it held.

A probe wraps the engine and records the pool's balance at every native call that consumes
a batch read back from a bucket. It holds each breaker to three things: those bytes are on
the pool inside every such call, the balance returns to where it started once the query
finishes, and the same is true when the consumer raises or the reader stops early.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.carbonite.memory.pool import current_process_pool, reset_process_pool
from batcher.carbonite.spill.store import TieredSpillStore
from batcher.config import Config, MemoryConfig, config_context

pytestmark = pytest.mark.integration

_CONSUMERS = (
    "batcher.dist.spill.aggregate",
    "batcher.dist.spill_breakers.join",
    "batcher.dist.spill_breakers.sort",
    "batcher.dist.spill_breakers.window",
)


class _Boom(RuntimeError):
    """The consumer failing part-way through a bucket."""


@pytest.fixture(autouse=True)
def _fresh_pool():
    reset_process_pool()
    yield
    reset_process_pool()


def _balance() -> int:
    pool = current_process_pool()
    return 0 if pool is None else pool.used


class _Probe:
    """The pool's balance at every native call that consumes a batch read back from a bucket."""

    def __init__(self, monkeypatch, *, fail: bool = False, fail_read: int = 0) -> None:
        self.read: list[pa.RecordBatch] = []  # kept alive, so their ids stay unique
        self.calls: list[tuple[int, int]] = []  # (bucket bytes in the call, balance during it)
        self.opened: list[str] = []
        self.released: list[str] = []
        self._fail = fail
        real_stream, real_release = TieredSpillStore.read_stream, TieredSpillStore.release
        probe, real = self, engine()

        def read_stream(store, handle):
            probe.opened.append(handle.path)
            if len(probe.opened) == fail_read:
                raise _Boom
            for batch in real_stream(store, handle):
                probe.read.append(batch)
                yield batch

        def release(store, handle):
            probe.released.append(handle.path)
            real_release(store, handle)

        class Probed:
            def __getattr__(self, name):
                return getattr(real, name)

            def execute_plan(self, ir, inputs, config):
                probe.note([batch for side in inputs for batch in side])
                return real.execute_plan(ir, inputs, config)

            def combine_finalize(self, keys, aggs, partials):
                probe.note(list(partials))
                return real.combine_finalize(keys, aggs, partials)

        monkeypatch.setattr(TieredSpillStore, "read_stream", read_stream)
        monkeypatch.setattr(TieredSpillStore, "release", release)
        for module in _CONSUMERS:
            monkeypatch.setattr(f"{module}.engine", Probed)

    def note(self, batches: list[pa.RecordBatch]) -> None:
        read = {id(b) for b in self.read}
        held = sum(b.nbytes for b in batches if id(b) in read)
        if held:
            self.calls.append((held, _balance()))
            if self._fail:
                raise _Boom


def _table(rows: int = 20_000, groups: int = 2_000) -> pa.Table:
    rng = np.random.default_rng(7)
    return pa.table(
        {
            "k": rng.integers(0, groups, rows).astype("int64"),
            "v": rng.integers(0, 1_000_000, rows).astype("int64"),
        }
    )


def _aggregate(ds):
    return ds.group_by("k").agg(s=bt.col("v").sum())


def _join(ds):
    names = bt.from_pydict({"k": list(range(2_000)), "name": [f"n{i}" for i in range(2_000)]})
    return ds.join(names, on="k")


def _sort(ds):
    return ds.sort("v")


def _window(ds):
    return ds.window(partition_by=["k"], order_by=[("v", False)], functions={"rk": "rank"})


_QUERIES = {"aggregate": _aggregate, "join": _join, "sort": _sort, "window": _window}


def _spilled(query, table):
    # The aggregate folds its partials in memory until they pass this budget, so a small one
    # is what makes it write buckets at all. It is also the re-split threshold, which the
    # aggregate's re-split honours by streaming; the others keep the default and read whole.
    held = 4096 if query is _aggregate else MemoryConfig().spill_bucket_max_bytes
    with config_context(Config().replace(memory=MemoryConfig(spill_bucket_max_bytes=held))):
        return query(bt.from_arrow(table)).collect(spill=True, num_partitions=4)


@pytest.mark.parametrize("name", sorted(_QUERIES))
def test_every_consumer_runs_with_its_bucket_on_the_pool(monkeypatch, name):
    table = _table()
    probe = _Probe(monkeypatch)
    got = _spilled(_QUERIES[name], table)

    assert probe.calls, "no native call consumed a spilled bucket, so nothing was measured"
    short = [(held, balance) for held, balance in probe.calls if balance < held]
    assert not short, f"(bucket bytes, pool balance) inside the consumer: {short}"
    assert _balance() == 0
    assert got.num_rows == _QUERIES[name](bt.from_arrow(table)).collect().num_rows


@pytest.mark.parametrize("name", sorted(_QUERIES))
def test_a_consumer_that_raises_hands_the_reservation_back(monkeypatch, name):
    probe = _Probe(monkeypatch, fail=True)
    with pytest.raises(_Boom):
        _spilled(_QUERIES[name], _table())
    assert probe.calls
    assert _balance() == 0


@pytest.mark.parametrize("name", ["join", "sort", "window"])
def test_a_reader_that_stops_early_hands_the_reservation_back(monkeypatch, name):
    probe = _Probe(monkeypatch)
    # A top-level sort, join or window streams from the bucket pipeline under iter_batches.
    stream = _QUERIES[name](bt.from_arrow(_table())).iter_batches()
    next(stream)
    assert probe.calls, "the first batch came from no spilled bucket"
    stream.close()
    assert _balance() == 0
    assert set(probe.opened) <= set(probe.released), "a bucket read before the stop kept its disk"


def test_a_join_holds_both_sides_of_its_bucket_pair_at_once(monkeypatch):
    """8,192 rows of one int64 column on each side is 131,072 bytes of input to one pair."""
    keys = pa.table({"k": np.arange(8_192, dtype="int64")})
    probe = _Probe(monkeypatch)
    got = (
        bt.from_arrow(keys).join(bt.from_arrow(keys), on="k").collect(spill=True, num_partitions=1)
    )
    assert got.num_rows == 8_192
    assert max(balance for _, balance in probe.calls) >= 131_072
    assert _balance() == 0


def test_a_failed_second_read_still_releases_both_sides_of_the_pair(monkeypatch):
    probe = _Probe(monkeypatch, fail_read=2)
    keys = pa.table({"k": np.arange(8_192, dtype="int64")})
    with pytest.raises(_Boom):
        bt.from_arrow(keys).join(bt.from_arrow(keys), on="k").collect(spill=True, num_partitions=1)
    assert len(probe.opened) == 2, probe.opened
    assert set(probe.opened) <= set(probe.released), "a side of the failed pair kept its disk"
    assert _balance() == 0
