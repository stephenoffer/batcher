"""The feedback row's attempt fields are an extension readers on either side tolerate (A9).

A1 added `query_id` and `attempt_id` to `OperatorFeedback`. A store is shared across processes,
and across versions, so two readers matter: one that predates a field reading a row that has
it, and this version reading a row written before it existed. Both are held here by planning a
query over stored rows of both shapes, one of them carrying a field no version has yet.

The extension must also cost a short scan nothing that grows with its input: the rows recorded
and the events published are per operator, never per row, and a scan has no attempt to record.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

import batcher as bt
import batcher.core as core
from batcher._internal import events
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hub import MetadataHub

pytestmark = pytest.mark.integration


def _query(n: int) -> bt.Dataset:
    left = bt.from_pydict({"k": [i % 7 for i in range(n)], "v": list(range(n))})
    right = bt.from_pydict({"k": list(range(7)), "w": [10 * i for i in range(7)]})
    return left.join(right, on="k").group_by("k").agg(s=(bt.col("v") + bt.col("w")).sum())


def _run(monkeypatch, hub: MetadataHub, n: int) -> dict:
    monkeypatch.setattr(core, "default_hub", lambda: hub)
    return _query(n).sort("k").collect(distributed=False).to_pydict()


def test_rows_from_older_and_newer_writers_are_read_when_planning(monkeypatch):
    first = MetadataHub(InProcessBackend())
    expected = _run(monkeypatch, first, 500)
    rows = [row for kind in first.op_stats_by_kind().values() for row in kind]
    assert rows and all(row["query_id"] for row in rows), "the run recorded no attributed rows"

    backend = InProcessBackend()
    for seq, row in enumerate(rows):
        # A field a later version adds, which this one has never heard of.
        newer = {**row, "next_version_field": {"nested": [1, 2]}}
        # The same row as it was stored before the attempt fields existed.
        older = {k: v for k, v in row.items() if k not in ("query_id", "attempt_id")}
        backend.put("op_stats", (int(row["op_id"]), 2 * seq), json.dumps(newer).encode())
        backend.put("op_stats", (int(row["op_id"]), 2 * seq + 1), json.dumps(older).encode())
    mixed = MetadataHub(backend)

    reads = Counter()
    for name in ("op_stats_by_kind", "op_stats_with_signature"):
        original = getattr(MetadataHub, name)

        def counted(self, *args, _name=name, _original=original, **kwargs):
            reads[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(MetadataHub, name, counted)

    assert _run(monkeypatch, mixed, 500) == expected
    assert sum(reads.values()) > 0, "planning never read the stored rows"
    loaded = [row for kind in mixed.op_stats_by_kind().values() for row in kind]
    assert any("next_version_field" in row for row in loaded)
    assert any("attempt_id" not in row for row in loaded)


def _recorded(monkeypatch, n: int) -> tuple[int, Counter]:
    hub = MetadataHub(InProcessBackend())
    seen: list[events.Event] = []
    unsubscribe = events.subscribe(seen.append)
    try:
        _run(monkeypatch, hub, n)
    finally:
        unsubscribe()
    rows = sum(len(kind) for kind in hub.op_stats_by_kind().values())
    kinds = Counter(e.kind for e in seen if e.kind != events.LOG)
    return rows, kinds


def test_what_a_query_records_does_not_grow_with_its_input(monkeypatch):
    rows_short, _ = _recorded(monkeypatch, 10)
    rows_mid, events_mid = _recorded(monkeypatch, 100_000)
    rows_large, events_large = _recorded(monkeypatch, 1_000_000)
    assert rows_short > 0
    assert rows_short == rows_mid == rows_large
    # Events are compared between two sizes on one execution path. A larger input moves to
    # the chunked executor, which announces itself with one phase of its own: one event per
    # query whatever the size, so comparing across that boundary would test the path choice.
    assert events_mid == events_large, (events_mid, events_large)
    assert events.DECISION in events_mid, "nothing was decided, so nothing was measured"


def test_a_scan_records_no_attempt(monkeypatch):
    hub = MetadataHub(InProcessBackend())
    seen: list[events.Event] = []
    unsubscribe = events.subscribe(seen.append)
    try:
        _run(monkeypatch, hub, 10)
    finally:
        unsubscribe()
    rows = [row for kind in hub.op_stats_by_kind().values() for row in kind]
    assert rows and all(row["attempt_id"] == "" for row in rows)
    attempts = [
        e for e in seen if e.kind == events.DECISION and e.fields.get("category") == "attempt"
    ]
    assert attempts == []
