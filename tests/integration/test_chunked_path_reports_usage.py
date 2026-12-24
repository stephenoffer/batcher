"""A query streamed in chunks reports what it cost, whichever route it streams by.

TPC-H q4 at sf100 kept 41 of 45 cores busy and reported none: its stages ran without the
query's profile. The route that pulls chunks through the control plane was not metered at all.
"""

from __future__ import annotations

import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col, core
from batcher._internal import events

pytestmark = pytest.mark.integration

_ROWS = 300_000
_KEYS = 20_000


@pytest.fixture
def usages():
    seen: list[dict] = []

    def record(event) -> None:
        if event.kind == events.QUERY_END and event.fields.get("usage"):
            seen.append(event.fields["usage"])

    unsubscribe = events.subscribe(record)
    yield seen
    unsubscribe()


@pytest.fixture
def facts(tmp_path):
    for part in range(3):
        rows = range(part * _ROWS // 3, (part + 1) * _ROWS // 3)
        table = pa.table({"k": [i % (2 * _KEYS) for i in rows], "v": [i % 50 for i in rows]})
        pq.write_table(table, tmp_path / f"part-{part}.parquet", row_group_size=20_000)
    return str(tmp_path / "part-*.parquet")


@pytest.fixture
def chunked(monkeypatch):
    from batcher.api.orchestration import chunked

    monkeypatch.setattr(chunked, "units_worthy", lambda _bytes: True)
    monkeypatch.setattr(chunked, "chunk_worthy", lambda _bytes: True)
    return chunked


def _assert_reports_its_cost(run, usages) -> None:
    usages.clear()
    before = time.process_time()
    run()
    used_ms = (time.process_time() - before) * 1e3
    assert len(usages) == 1
    usage = usages[0]
    assert usage["wall_ms"] > 0
    assert 0 < usage["cpu_ms"] <= used_ms * 1.05
    assert usage["cores_busy"] > 0


def test_a_staged_plan_reports_what_its_stages_cost(
    monkeypatch, usages, facts, chunked, tmp_path_factory
):
    from batcher.kyber.optimizer import sideways

    monkeypatch.setattr(sideways, "SIDEWAYS_MIN_ROWS", 1)
    staged: list[bool] = []
    real = chunked.run_staged_sideways

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        staged.append(out is not None)
        return out

    monkeypatch.setattr(chunked, "run_staged_sideways", spy)
    dim = tmp_path_factory.mktemp("dim") / "dim.parquet"
    pq.write_table(pa.table({"p": list(range(_KEYS)), "b": [i % 50 for i in range(_KEYS)]}), dim)
    session = bt.Session()
    session.register("facts", bt.read.parquet(facts))
    session.register("dim", bt.read.parquet(str(dim)))
    query = session.sql(
        "SELECT b, count(*) AS n FROM dim WHERE b IN (3, 7) "
        "AND EXISTS (SELECT 1 FROM facts WHERE k = p) GROUP BY b ORDER BY b"
    )
    _assert_reports_its_cost(query.collect, usages)
    assert any(staged), "the plan did not run in stages"


def test_chunks_pulled_through_the_control_plane_are_metered(monkeypatch, usages, facts, chunked):
    from batcher.dist.spill import scratch

    monkeypatch.setattr(chunked, "_unit_read", lambda *_args: None)
    monkeypatch.setattr(scratch, "spill_chunk_bytes", lambda: 1)
    ops: list[dict] = []
    chunks: list[int] = []
    real = core.execute_local_chunked

    def spy(plan, sources, driving, incoming, *rest):
        def counted():
            for chunk in incoming:
                chunks.append(sum(b.num_rows for b in chunk))
                yield chunk

        out = real(plan, sources, driving, counted(), *rest)
        ops.extend(out[1])
        return out

    monkeypatch.setattr(core, "execute_local_chunked", spy)
    query = bt.read.parquet(facts).filter(col("v") < 10).group_by("k").agg(n=col("v").count())
    _assert_reports_its_cost(lambda: query.collect(distributed=False), usages)
    # The counts Kyber learns from are the query's, not one chunk's.
    assert len(chunks) > 1
    aggregate = next(op for op in ops if op["kind"] == "aggregate")
    assert aggregate["rows_in"] == sum(1 for i in range(_ROWS) if i % 50 < 10)
    assert aggregate["rows_out"] == len({i % (2 * _KEYS) for i in range(_ROWS) if i % 50 < 10})
