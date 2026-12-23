"""A buffer is counted once however many views share it, and every residual stays visible.

Review action MM06. Two halves:

* **Ownership.** A zero-copy slice pins its whole parent, so `retained_bytes` charges each
  slice the parent's size, and summing it across sibling slices charged the parent once per
  slice: sixteen slices of a 128 MiB table reported 2 GiB. `total_retained_bytes` charges
  each underlying buffer once, by address; the in-memory source's size and the `update`-mode
  copy of a streaming result now use it.
* **Reconciliation.** The ledger reported reserved, resident and unaccounted bytes, but not
  how its figures overlap: Python-side Arrow buffers and mapped file pages both sit inside
  "unaccounted". It now reports the mapped (file-backed) pages on Linux and the residual
  left once reservations, pyarrow's pool and mapped pages are taken out.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.carbonite.memory import ledger, probe
from batcher.io.source.inmemory import InMemorySource
from batcher.plan.types import total_retained_bytes

pytestmark = pytest.mark.unit

_MIB = 1 << 20


def _sliced(total_rows: int, pieces: int) -> list[pa.RecordBatch]:
    table = pa.table({"v": pa.array(range(total_rows), type=pa.int64())})
    return table.to_batches(max_chunksize=total_rows // pieces)


def test_an_in_memory_source_counts_a_shared_buffer_once():
    batches = _sliced(1 << 22, 16)  # 32 MiB in one buffer, as 16 zero-copy slices
    assert len(batches) == 16
    size = InMemorySource(batches).statistics().byte_size
    assert size == total_retained_bytes(batches)
    assert 32 * _MIB <= size < 33 * _MIB


def test_the_update_mode_result_copy_counts_a_shared_buffer_once():
    from batcher.core.streaming_query.processors import AggregateProcessor

    processor = AggregateProcessor.__new__(AggregateProcessor)
    processor._previous = pa.Table.from_batches(_sliced(1 << 22, 16))
    assert 32 * _MIB <= processor._previous_bytes() < 33 * _MIB


def test_ten_views_of_one_buffer_are_one_allocation_in_the_ledger():
    before = ledger.memory_ledger()["pyarrow_allocated_bytes"]
    parent = pa.array(range(8 * _MIB), type=pa.int64())  # 64 MiB
    views = [parent.slice(i * 1000, 1000) for i in range(10)]
    grew = ledger.memory_ledger()["pyarrow_allocated_bytes"] - before
    assert 64 * _MIB <= grew < 65 * _MIB
    assert len(views) == 10


def _patch(monkeypatch, *, rss, mapped, pyarrow, reserved):
    monkeypatch.setattr(ledger, "current_process_pool", lambda: None)
    monkeypatch.setattr(ledger, "engine_pool_stats", lambda: {"used_bytes": reserved})
    monkeypatch.setattr(ledger.probe, "process_rss_bytes", lambda: rss)
    monkeypatch.setattr(ledger.probe, "process_file_backed_bytes", lambda: mapped)
    monkeypatch.setattr(ledger.probe, "cgroup_current_bytes", lambda: None)
    monkeypatch.setattr(ledger.pa, "total_allocated_bytes", lambda: pyarrow)


def test_each_residual_is_reported_separately(monkeypatch):
    _patch(monkeypatch, rss=2048 * _MIB, mapped=300 * _MIB, pyarrow=200 * _MIB, reserved=500 * _MIB)
    out = ledger.memory_ledger()
    out = {k: v // _MIB if isinstance(v, int) else v for k, v in out.items()}
    # resident = mapped + anonymous; unaccounted = resident - reserved still holds both
    # the mapped pages and pyarrow's buffers, and unattributed is what is left of it.
    assert out["unaccounted_bytes"] == 1548
    assert out["file_backed_bytes"] == 300
    assert out["unattributed_bytes"] == 2048 - 300 - 500 - 200


def test_without_a_mapped_page_reader_the_residual_still_subtracts_what_it_can(monkeypatch):
    _patch(monkeypatch, rss=1024 * _MIB, mapped=None, pyarrow=1500 * _MIB, reserved=0)
    out = ledger.memory_ledger()
    assert out["file_backed_bytes"] is None
    assert out["unattributed_bytes"] == 0  # floored: an allocation need not be resident


def test_file_backed_pages_come_from_statm_on_linux(monkeypatch):
    # statm fields: size resident shared text lib data dt, in pages.
    monkeypatch.setattr(probe, "read_live_text", lambda path: "900 500 120 10 0 300 0\n")
    monkeypatch.setattr(probe, "_page_size", lambda: 4096)
    assert probe.process_file_backed_bytes() == 120 * 4096
    monkeypatch.setattr(probe, "read_live_text", lambda path: None)
    assert probe.process_file_backed_bytes() is None
