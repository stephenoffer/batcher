"""A replayed micro-batch under `max_rows_per_file` lands whole, never mixed with a dead attempt.

Review action ST08. A capped micro-batch is several files, each written atomically, and a
replay used to skip every chunk already present and write the rest. That is only right when
the replay cuts the rows at the same places in the same order. Change the cap, or replay an
aggregate whose rows come back in another order, and the surviving chunks of the dead
attempt overlap the new ones: some rows twice, others never. Now a micro-batch the sink may
not be the first to attempt (the first one a run writes, or one it has written before) has
its stale chunks cleared before it is written, so the files on disk are one attempt's. A
committed micro-batch is never replayed, so nothing a commit vouched for is touched.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.io.formats import SINKS
from batcher.io.formats.streaming.sinks import FileStreamSink

pytestmark = pytest.mark.integration

_ROWS = pa.table({"v": pa.array(range(16), type=pa.int64())})


class _Died(Exception):
    """The process died while writing a chunk."""


def _values(out: Path) -> list[int]:
    return sorted(
        v for f in out.glob("*.parquet") for v in pq.read_table(f).column("v").to_pylist()
    )


def _die_at(monkeypatch: pytest.MonkeyPatch, chunk: str) -> None:
    """Make the parquet sink die when it reaches the chunk named `chunk`, until undone."""
    sink = type(SINKS.get("parquet")())
    real = sink.write

    def write(self, table, path, *, resume=False):
        if path.endswith(f"{chunk}.parquet"):
            raise _Died(path)
        return real(self, table, path, resume=resume)

    monkeypatch.setattr(sink, "write", write)


def _attempt(out: Path, cap: int | None, table: pa.Table = _ROWS) -> str | None:
    """One process's attempt at micro-batch 7: a new sink, as a restart builds."""
    return FileStreamSink(str(out), "parquet", max_rows_per_file=cap).write_batch(7, table)


@pytest.mark.parametrize("cap", [3, 4, 5, None])
def test_dying_after_part_2_of_4_then_restarting_with_any_cap_writes_each_row_once(
    tmp_path, monkeypatch, cap
):
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        _die_at(m, "part-batch00007-00002")
        with pytest.raises(_Died):
            _attempt(out, 4)
    assert len(list(out.glob("*.parquet"))) == 2  # parts 0 and 1 of 4 survived the death
    _attempt(out, cap)
    assert _values(out) == list(range(16))


def test_a_replay_whose_rows_come_back_reordered_writes_each_row_once(tmp_path, monkeypatch):
    # The same cap, but an aggregate's groups need not come back in the same order.
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        _die_at(m, "part-batch00007-00002")
        with pytest.raises(_Died):
            _attempt(out, 4)
    _attempt(out, 4, _ROWS.take(list(reversed(range(16)))))
    assert _values(out) == list(range(16))


def test_a_complete_single_file_attempt_is_kept_and_stale_chunks_go(tmp_path, monkeypatch):
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        _die_at(m, "part-batch00007-00002")
        with pytest.raises(_Died):
            _attempt(out, 4)
    first = _attempt(out, None)  # completes as one file, then the process dies uncommitted
    assert _attempt(out, None) == first  # the replay keeps that file
    assert _attempt(out, 4) == first  # whatever cap it now has
    assert sorted(f.name for f in out.glob("*.parquet")) == ["part-batch00007.parquet"]
    assert _values(out) == list(range(16))


def test_only_a_micro_batch_another_attempt_may_have_touched_is_probed(tmp_path, monkeypatch):
    # The first write of a run, and a replay inside it after an in-process recovery: not
    # every micro-batch, which would cost a request each on an object store.
    out = tmp_path / "out"
    sink = FileStreamSink(str(out), "parquet", max_rows_per_file=4)
    probed: list[int] = []
    real = FileStreamSink._clear_chunks

    def spy(self, batch_id):
        probed.append(batch_id)
        return real(self, batch_id)

    monkeypatch.setattr(FileStreamSink, "_clear_chunks", spy)
    for batch_id in range(5):
        sink.write_batch(batch_id, _ROWS)
    sink.write_batch(4, _ROWS)
    assert probed == [0, 4]
    assert len(_values(out)) == 16 * 5


def test_a_stream_restarted_with_a_new_cap_after_dying_mid_batch_writes_each_row_once(
    tmp_path, monkeypatch
):
    out, ckpt = tmp_path / "out", str(tmp_path / "ckpt")

    def run(cap: int) -> None:
        query = bt.read.rate(16, num_rows=16, pace=False).write(
            str(out),
            format="parquet",
            trigger=bt.Trigger.available_now(),
            max_rows_per_file=cap,
            checkpoint=ckpt,
        )
        query.await_termination()

    with monkeypatch.context() as m:
        _die_at(m, "part-batch00000-00002")
        with pytest.raises(_Died):
            run(4)
    run(3)
    values = sorted(
        v for f in out.glob("*.parquet") for v in pq.read_table(f).column("value").to_pylist()
    )
    assert values == list(range(16))
