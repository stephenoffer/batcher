"""An incremental file stream restarted at any boundary writes every row exactly once.

The source's position used to name only the files it had finished, and it marked a file
finished only after yielding its last batch, which Python runs when the consumer asks for
the *next* one. So the epoch carrying a file's tail committed a position that did not
mention the file, and a stop in the trigger wait came back to read the whole file again
under new batch ids, where the sink's by-id dedup could not catch it. These tests stop or
kill the query at each step of a micro-batch, restart it on the same checkpoint, and
compare the destination against the rows the files hold.
"""

from __future__ import annotations

import glob
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import IOError, PlanError
from batcher.core.streaming_runner import LocalRunner
from batcher.io.formats import SOURCES
from batcher.io.formats.streaming.autoloader import IncrementalFileSource
from batcher.io.formats.streaming.checkpoint.store import CheckpointStore
from batcher.io.formats.streaming.seen_store import SeenStore
from batcher.io.formats.streaming.sinks import FileStreamSink

pytestmark = pytest.mark.integration


class _Killed(RuntimeError):
    """Stands in for the process dying: not a transient fault, so nothing retries it."""


def _write_ipc(path: str, ids: list[int], rows_per_batch: int) -> None:
    """An Arrow IPC file whose record batches the reader yields exactly as written."""
    table = pa.table({"id": ids})
    with pa.OSFile(path, "wb") as out, pa.ipc.new_file(out, table.schema) as writer:
        for batch in table.to_batches(max_chunksize=rows_per_batch):
            writer.write_batch(batch)


class _Dirs:
    def __init__(self, root) -> None:
        self.src, self.out = str(root / "in"), str(root / "out")
        self.ck, self.state = str(root / "ck"), str(root / "state")
        os.makedirs(self.src)

    def file(self, name: str, ids: list[int], rows_per_batch: int) -> str:
        path = os.path.join(self.src, name)
        _write_ipc(path, ids, rows_per_batch)
        return path

    def query(self, trigger=None):
        ds = bt.read.files_incremental(self.src, "arrow", state_dir=self.state)
        trigger = trigger or bt.Trigger.available_now()
        return ds.write(self.out, format="parquet", trigger=trigger, checkpoint=self.ck)

    def ids(self, *, committed_only: bool = False) -> list[int]:
        """Every id in the destination; with `committed_only`, in committed batches only."""
        last = CheckpointStore(self.ck).commits.last_committed() if committed_only else None
        ids: list[int] = []
        for path in sorted(glob.glob(os.path.join(self.out, "part-batch*.parquet"))):
            batch_id = int(os.path.basename(path)[len("part-batch") :][:5])
            if committed_only and (last is None or batch_id > last):
                continue
            ids.extend(pq.read_table(path).column("id").to_pylist())
        return sorted(ids)

    def acknowledged(self) -> set[str]:
        store = SeenStore(os.path.join(self.state, "arrow_seen.sqlite"))
        try:
            listed = sorted(glob.glob(os.path.join(self.src, "*.arrow")))
            return set(listed) - set(store.unseen(listed))
        finally:
            store.close()


def _kill(monkeypatch, window: str, at_batch: int) -> None:
    """Make the query die at `window` during micro-batch `at_batch`, once."""
    fired = {"done": False, "committed": None}

    def once(batch_id) -> None:
        if batch_id == at_batch and not fired["done"]:
            fired["done"] = True
            raise _Killed(window)

    real_write, real_commit = FileStreamSink.write_batch, CheckpointStore.commit
    real_ack = LocalRunner.acknowledge

    def write_batch(self, batch_id, table):
        if window == "before_sink_write":
            once(batch_id)
        token = real_write(self, batch_id, table)
        if window == "after_sink_write":
            once(batch_id)
        return token

    def commit(self, batch_id, sink_token=None):
        if window == "before_commit":
            once(batch_id)
        real_commit(self, batch_id, sink_token)
        fired["committed"] = batch_id
        if window == "after_commit":
            once(batch_id)

    def acknowledge(self):
        real_ack(self)
        if window == "after_ack":
            once(fired["committed"])

    monkeypatch.setattr(FileStreamSink, "write_batch", write_batch)
    monkeypatch.setattr(CheckpointStore, "commit", commit)
    monkeypatch.setattr(LocalRunner, "acknowledge", acknowledge)


def _killed_run(dirs: _Dirs, monkeypatch, window: str, at_batch: int) -> None:
    with monkeypatch.context() as patch:
        _kill(patch, window, at_batch)
        with pytest.raises(_Killed):
            dirs.query().await_termination()


def test_a_stop_in_the_trigger_wait_restarts_without_reading_the_file_again(tmp_path):
    """The review's probe: two one-row batches, a stop after both, then a restart."""
    dirs = _Dirs(tmp_path)
    path = dirs.file("a.arrow", [101, 102], rows_per_batch=1)
    query = dirs.query(bt.Trigger.processing_time("1 second"))
    deadline = time.monotonic() + 30
    while len(query.recent_progress) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [p.num_input_rows for p in query.recent_progress] == [1, 1]
    query.stop()  # lands in the trigger wait after the batch carrying the file's tail
    # Finished in the epoch that carried its tail, so the restart need not even reopen it.
    assert dirs.acknowledged() == {path}
    dirs.query().await_termination()
    assert dirs.ids() == [101, 102]


def test_a_finished_query_closes_its_sources_seen_store(tmp_path, monkeypatch):
    """It stayed open, so Windows refused to delete the state directory of a stopped stream."""
    opened: list[SeenStore] = []
    closed: list[SeenStore] = []
    real_init, real_close = SeenStore.__init__, SeenStore.close
    monkeypatch.setattr(
        SeenStore, "__init__", lambda self, path: opened.append(self) or real_init(self, path)
    )
    monkeypatch.setattr(SeenStore, "close", lambda self: closed.append(self) or real_close(self))
    dirs = _Dirs(tmp_path)
    dirs.file("a.arrow", [1, 2, 3], 1)
    assert dirs.query().await_termination(timeout=60)
    assert opened, "the query never opened a seen-store, so nothing was tested"
    assert all(any(store is c for c in closed) for store in opened)


@pytest.mark.parametrize("rows_per_batch", [2, 3])
@pytest.mark.parametrize("stop_after", [0, 1, 2])
def test_a_restart_after_every_batch_of_a_file_reads_each_row_once(
    tmp_path, monkeypatch, rows_per_batch, stop_after
):
    dirs = _Dirs(tmp_path)
    ids = list(range(3 * rows_per_batch))
    path = dirs.file("a.arrow", ids, rows_per_batch)
    _killed_run(dirs, monkeypatch, "after_ack", stop_after)
    # The run really stopped short: only the batches before the kill are there.
    assert dirs.ids() == ids[: (stop_after + 1) * rows_per_batch]
    # A part-read file is not acknowledged; one whose last batch committed already is.
    assert dirs.acknowledged() == ({path} if stop_after == 2 else set())
    dirs.query().await_termination()
    assert dirs.ids() == ids


_WINDOWS = ["before_sink_write", "after_sink_write", "before_commit", "after_commit", "after_ack"]


@pytest.mark.parametrize("at_batch", range(5))
@pytest.mark.parametrize("window", _WINDOWS)
def test_a_crash_at_each_boundary_never_acknowledges_ahead_of_the_commit(
    tmp_path, monkeypatch, window, at_batch
):
    """Five epochs over two files, killed at each step of each one, then restarted."""
    dirs = _Dirs(tmp_path)
    dirs.file("a.arrow", [1, 2, 3], rows_per_batch=1)
    dirs.file("b.arrow", [10, 20], rows_per_batch=1)
    _killed_run(dirs, monkeypatch, window, at_batch)
    # The durable cursor never leads the committed state: every row of every file the
    # seen-store acknowledges is in a committed batch.
    committed = dirs.ids(committed_only=True)
    for path in dirs.acknowledged():
        rows = pa.ipc.open_file(path).read_all().column("id").to_pylist()
        assert set(rows) <= set(committed), (window, at_batch, path)
    dirs.query().await_termination()
    assert dirs.ids() == [1, 2, 3, 10, 20]


@pytest.mark.parametrize("mid_file", [False, True], ids=["file-start", "mid-file"])
def test_a_file_arriving_before_the_replay_is_not_swallowed_by_the_old_batch_id(
    tmp_path, monkeypatch, mid_file
):
    """The sink already holds the uncommitted batch, so its replay must be the same rows."""
    dirs = _Dirs(tmp_path)
    dirs.file("m.arrow", [1, 2, 3], rows_per_batch=1)
    _killed_run(dirs, monkeypatch, "after_sink_write", 1 if mid_file else 0)
    dirs.file("a.arrow", [100], rows_per_batch=1)  # sorts before m.arrow
    dirs.query().await_termination()
    assert dirs.ids() == [1, 2, 3, 100]


def _rechunk_reader(monkeypatch, rows: int) -> None:
    """Make the Arrow reader yield `rows`-row batches, as a different reader might."""
    reader = SOURCES.get("arrow")
    real = reader.iter_batches

    def iter_batches(self, projection=None):
        table = pa.Table.from_batches(list(real(self, projection))).combine_chunks()
        yield from table.to_batches(max_chunksize=rows)

    monkeypatch.setattr(reader, "iter_batches", iter_batches)


@pytest.mark.parametrize("window", ["after_ack", "after_sink_write"])
def test_the_cursor_counts_rows_so_a_changed_batch_size_still_resumes_exactly(
    tmp_path, monkeypatch, window
):
    dirs = _Dirs(tmp_path)
    dirs.file("a.arrow", list(range(6)), rows_per_batch=2)
    _killed_run(dirs, monkeypatch, window, 1)
    with monkeypatch.context() as patch:
        _rechunk_reader(patch, 4)
        dirs.query().await_termination()
    assert dirs.ids() == list(range(6))


def test_a_file_replaced_after_its_rows_were_committed_is_refused(tmp_path, monkeypatch):
    dirs = _Dirs(tmp_path)
    path = dirs.file("a.arrow", [1, 2, 3], rows_per_batch=1)
    _killed_run(dirs, monkeypatch, "after_ack", 0)
    _write_ipc(path, [7, 8, 9, 10], rows_per_batch=1)
    os.utime(path, (1, 1))  # a different mtime even on a coarse-clock filesystem
    # Refused at start, before a row is read: recovery verifies the file it resumes.
    with pytest.raises(IOError, match=r"a\.arrow changed"):
        dirs.query()


def test_a_checkpoint_from_before_the_row_cursor_resumes_with_a_warning(tmp_path):
    """The position kind earlier releases wrote loads as it always did, and says what it risks."""
    dirs = _Dirs(tmp_path)
    finished = dirs.file("a.arrow", [1], rows_per_batch=1)
    dirs.file("b.arrow", [2, 3], rows_per_batch=1)
    store = CheckpointStore(dirs.ck)
    store.record_offsets(0, {0: {"pending": [finished]}})
    store.commit(0)
    store.close()
    with pytest.warns(UserWarning, match=r"b\.arrow is read from its first row"):
        dirs.query().await_termination()
    # The legacy position's file is acknowledged rather than read again.
    assert dirs.ids() == [2, 3]


def _position(**kwargs) -> dict:
    state = {"v": 2, "done": [], "current": None}
    state.update(kwargs)
    return state


def test_a_distributed_epoch_refuses_a_checkpoint_stopped_part_way_through_a_file(tmp_path):
    """A worker reads whole files, so it would write the committed rows again."""
    dirs = _Dirs(tmp_path)
    path = dirs.file("a.arrow", [1, 2, 3], rows_per_batch=1)
    source = IncrementalFileSource(dirs.src, "arrow", state_dir=dirs.state)
    stat = os.stat(path)
    current = {"path": path, "id": [stat.st_size, stat.st_mtime], "rows": 1}
    source.seek(_position(current=current))
    with pytest.raises(PlanError, match="part-way through"):
        source.splits()
    source.close()


def test_a_distributed_replay_hands_out_the_recorded_files_not_a_new_listing(tmp_path):
    dirs = _Dirs(tmp_path)
    recorded = dirs.file("m.arrow", [1], rows_per_batch=1)
    dirs.file("a.arrow", [2], rows_per_batch=1)  # arrived later, sorts earlier
    source = IncrementalFileSource(dirs.src, "arrow", state_dir=dirs.state)
    stat = os.stat(recorded)
    source.replay(_position(done=[{"path": recorded, "id": [stat.st_size, stat.st_mtime]}]))
    assert [split.path for split in source.splits()] == [recorded]
    # The next epoch discovers what the replay did not hand out.
    assert [split.path for split in source.splits()] == [os.path.join(dirs.src, "a.arrow")]
    source.close()
