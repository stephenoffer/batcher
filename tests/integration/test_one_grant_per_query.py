"""One query, one memory grant: sized, admitted and reserved against one figure (A4).

Three defects shared a cause, that each question a query asked about memory re-read it:

* the manager that sized the query and the one that admitted it each sampled the envelope, so
  a query could be sized against one figure and admitted against another;
* the sizing was read before the query waited for its execution slot, and never again;
* the in-memory route decided against the input *plus* the plan's working state, and then
  reserved only the state. Two queries seeing the same free bytes could both decide to read
  their whole input resident, and the reservations, being atomic, never noticed.

Now a manager built for the same query copies the owner's envelope and revision, the owner
re-reads once its slot is granted and narrows the grant if memory fell, and the in-memory
route reserves the total it decided on.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
import batcher.core as core
from batcher import carbonite
from batcher.carbonite.memory import PressureLevel, PressureMonitor
from batcher.carbonite.memory.pool import process_pool
from batcher.carbonite.policies.spill_advice import SpillAdvisor
from batcher.config import active_config, config_context
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hub import MetadataHub

pytestmark = pytest.mark.integration

relational = importlib.import_module("batcher.api.orchestration.run.relational")

GIB = 1 << 30


def _envelopes(monkeypatch, *readings: int) -> None:
    """Make successive envelope samples return `readings`, the last one repeating."""
    left = list(readings)

    def sample(self) -> int:
        return left.pop(0) if len(left) > 1 else left[0]

    monkeypatch.setattr(PressureMonitor, "envelope_bytes", sample)


def _envelope_falls_at_the_slot(monkeypatch, before: int, after: int) -> None:
    """Sample `before` until the query's execution slot is granted, `after` from then on."""
    granted = []
    monkeypatch.setattr(
        PressureMonitor, "envelope_bytes", lambda self: after if granted else before
    )
    admit = carbonite.ResourceManager.admit

    @contextlib.contextmanager
    def slot(self):
        with admit(self) as grant:
            granted.append(1)
            yield grant

    monkeypatch.setattr(carbonite.ResourceManager, "admit", slot)


def test_a_manager_for_the_same_query_reads_the_owners_envelope(monkeypatch):
    _envelopes(monkeypatch, 8 * GIB, 2 * GIB)
    owner = carbonite.ResourceManager()
    child = carbonite.ResourceManager(owner=owner)
    assert child.stats()["envelope_bytes"] == owner.stats()["envelope_bytes"] == 8 * GIB
    assert child.revision == owner.revision == 0


def test_revalidating_narrows_the_grant_and_never_widens_it(monkeypatch):
    _envelopes(monkeypatch, 8 * GIB, 2 * GIB, 4 * GIB)
    owner = carbonite.ResourceManager()
    assert owner.revalidate() == 1
    assert owner.stats()["envelope_bytes"] == 2 * GIB
    assert owner.revalidate() == 1, "memory that returned mid-query widened the grant"
    assert owner.stats()["envelope_bytes"] == 2 * GIB
    child = carbonite.ResourceManager(owner=owner)
    assert (child.revision, child.stats()["envelope_bytes"]) == (1, 2 * GIB)


def test_the_query_is_sized_and_admitted_after_its_slot_against_one_figure(monkeypatch):
    # The envelope falls while the query waits for its slot.
    _envelope_falls_at_the_slot(monkeypatch, 8 * GIB, 2 * GIB)
    seen: dict[str, tuple[int, int]] = {}
    for name in ("recommended_config", "validate"):
        original = getattr(carbonite.ResourceManager, name)

        def spied(self, *args, _name=name, _original=original, **kwargs):
            seen[_name] = (self.stats()["envelope_bytes"], getattr(self, "revision", None))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(carbonite.ResourceManager, name, spied)
    ds = bt.from_pydict({"k": [1, 2, 1], "v": [1, 2, 3]}).group_by("k").agg(s=bt.col("v").sum())
    assert ds.sort("k").collect(distributed=False).to_pydict() == {"k": [1, 2], "s": [4, 2]}
    assert seen["recommended_config"] == seen["validate"] == (2 * GIB, 1), seen


def test_a_dispatch_cites_the_grant_revision_it_was_sized_against(monkeypatch):
    # The envelope every distributed dispatch is sized from carries the revision of the
    # query's grant, and an admission manager built after a narrowing cites the new one.
    _envelopes(monkeypatch, 8 * GIB, 2 * GIB)
    owner = carbonite.ResourceManager()
    plan = bt.from_pydict({"k": [1, 2], "v": [3, 4]}).group_by("k").agg(s=bt.col("v").sum())
    from batcher import kyber

    physical = kyber.optimize(plan._plan, sources=plan._sources)
    assert owner.scheduling_envelope(physical).grant_revision == 0
    owner.revalidate()
    admitted = carbonite.ResourceManager(owner=owner)
    assert admitted.scheduling_envelope(physical).grant_revision == owner.revision == 1


@pytest.fixture
def parquet_input(tmp_path):
    n = 400_000
    path = tmp_path / "t.parquet"
    pq.write_table(
        pa.table({"k": pa.array([i % 7 for i in range(n)]), "v": pa.array(range(n))}), path
    )
    return path


def _aggregate(path) -> bt.Dataset:
    return bt.read.parquet(str(path)).group_by("k").agg(s=bt.col("v").sum())


def test_a_query_cannot_spend_bytes_another_query_holds(monkeypatch, parquet_input):
    """The input it would read resident is more than the pool has free, so it goes out of core.

    The bytes another query holds are taken directly from the pool, which is what that query's
    reservation does. Its own working state, a handful of groups, would fit; its input would not.
    """
    monkeypatch.setattr(core, "default_hub", lambda: MetadataHub(InProcessBackend()))
    # The in-memory route is the one under test; streaming the input is another way around it.
    monkeypatch.setattr(relational, "run_chunked", lambda *a, **k: None)
    seen: dict[str, int] = {}
    original = SpillAdvisor.resident_total_exceeds_budget

    def recorded(self, input_bytes, plan, *, held_bytes=0):
        seen["input"], seen["peak"] = input_bytes - held_bytes, self.peak_bytes(plan)
        return original(self, input_bytes, plan, held_bytes=held_bytes)

    monkeypatch.setattr(SpillAdvisor, "resident_total_exceeds_budget", recorded)
    resident = []
    execute = relational._execute_in_memory

    def counted(*args, **kwargs):
        resident.append(1)
        return execute(*args, **kwargs)

    monkeypatch.setattr(relational, "_execute_in_memory", counted)

    expected = {"k": list(range(7)), "s": [sum(range(k, 400_000, 7)) for k in range(7)]}
    assert _aggregate(parquet_input).sort("k").collect(distributed=False).to_pydict() == expected
    assert resident == [1], "the control did not run resident, so there is nothing to take away"
    assert seen["input"] > 4 * seen["peak"], seen

    # Large enough that live pressure, read against the cap, stays calm: the pool is the
    # subject here, and reserving from it is accounting, not allocation.
    cap = 64 * GIB
    # Held this close to full, the pool also reads as memory pressure, which sends a query
    # out of core for a reason of its own. The shape this stands for is a pool well short of
    # full whose remainder is still less than the next query's input -- calm by every
    # pressure reading, and needing inputs too large for a unit test -- so pressure is held
    # calm here and the reservation alone has to keep the input out of the held bytes.
    monkeypatch.setattr(PressureMonitor, "classify", lambda self: PressureLevel.NORMAL)
    cfg = active_config()
    pinned = cfg.replace(memory=dataclasses.replace(cfg.memory, max_memory_bytes=cap))
    with config_context(pinned):
        pool = process_pool(int(cap * pinned.memory.hard_limit))
        with pool.reserve(pool.limit - seen["input"] // 2) as held:
            assert held
            resident.clear()
            got = _aggregate(parquet_input).sort("k").collect(distributed=False).to_pydict()
    assert got == expected
    assert resident == [], "the query read its input resident into bytes another query held"
