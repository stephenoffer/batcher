"""Distributed continuous streaming — the epoch fans out, the commit does not.

A `distributed=True` streaming write with a continuous / processing-time trigger runs each
micro-batch as a cluster-wide epoch: the workers read their share, run the plan, and stage
data files *without committing*; the driver then publishes the whole epoch as **one**
transaction. What these tests hold the implementation to:

* the log records **one transaction per micro-batch** — not one per worker, and not one per
  file (the thing that makes a Delta log stop describing the stream that wrote it);
* a **replayed** epoch adds no rows and no transaction (exactly-once), because it finds its
  own ``txn`` already committed;
* an **interrupted** epoch loses nothing: its files were never confirmed, so the next run
  picks them up again;
* the distributed result is **identical** to the single-node one — including for a
  streaming aggregation, which fans out as `partial` and merges with `combine`.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import PlanError

pytestmark = pytest.mark.integration

deltalake = pytest.importorskip("deltalake")


def _land(directory, batch: int, files: int = 3, per_file: int = 10) -> None:
    """Drop `files` new parquet files into the watched directory (an Auto Loader arrival)."""
    for i in range(files):
        start = batch * 1000 + i * per_file
        pq.write_table(
            pa.table({"id": list(range(start, start + per_file))}),
            f"{directory}/b{batch:03d}f{i:03d}.parquet",
        )


def _stream(src, state, out, ckpt, *, trigger=None, workers=4, plan=lambda ds: ds):
    ds = bt.read.files_incremental(str(src), "parquet", state_dir=str(state))
    query = plan(ds).write(
        str(out),
        format="delta",
        trigger=trigger or bt.Trigger.available_now(),
        checkpoint=str(ckpt),
        distributed=True,
        num_workers=workers,
    )
    query.await_termination()
    return query


def _ids(path) -> list[int]:
    return sorted(bt.read(str(path), format="delta").to_pydict()["id"])


def _commits(path) -> int:
    # `list`: deltalake 1.7 returns the history as a lazy iterator, not a list.
    return len(list(deltalake.DeltaTable(str(path)).history()))


def test_each_micro_batch_is_exactly_one_transaction(cluster_tmp_path):
    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()

    # One progress record per arrival, with a strictly increasing id — **not** `batch_id ==
    # batch`. The ids are not consecutive across runs and are not meant to be: when a bounded
    # source reports itself spent, `engine._checkpoint_drain` records its terminal position
    # under the *next* batch id and commits it, so an `available_now` run that processes one
    # micro-batch claims two ids and the next run starts two later (measured: 0, 2, 4). That
    # marker carries no rows and writes to no sink, which is why the commit count below is
    # still three — and it is exactly what stops a restart from replaying the whole final
    # window, so the numbering is the deliberate cost of a correctness property.
    seen: list[int] = []
    for batch in range(3):
        _land(src, batch)
        query = _stream(src, state, out, ckpt)
        ids = [p.batch_id for p in query.recent_progress]
        assert len(ids) == 1, f"arrival {batch} ran {len(ids)} micro-batches, expected one"
        seen += ids
    assert seen == sorted(seen) and len(set(seen)) == 3, f"batch ids must advance: {seen}"

    table = deltalake.DeltaTable(str(out))
    # Three arrivals, three micro-batches, three commits — even though several workers
    # each wrote their own data file within every one of them.
    assert _commits(out) == 3
    assert len(table.file_uris()) > 3, "the epochs should have been written in parallel"
    assert _ids(out) == sorted(i for b in range(3) for i in range(b * 1000, b * 1000 + 30))


def test_a_replayed_micro_batch_adds_no_rows_and_no_transaction(cluster_tmp_path):
    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()
    _land(src, 0)
    _stream(src, state, out, ckpt)
    before_rows, before_commits = _ids(out), _commits(out)

    # Re-run the same query against the same checkpoint with nothing new to read.
    _stream(src, state, out, ckpt)

    assert _ids(out) == before_rows
    assert _commits(out) == before_commits


def test_an_interrupted_epoch_is_replayed_not_lost(cluster_tmp_path):
    """A crash between discovery and the commit must not swallow the files.

    Discovery used to mark a file seen the moment it was *listed*, so a query that died
    mid-epoch came back to a store that already claimed those files and skipped them
    forever. The durable store now only records what has been published.
    """
    from batcher.io.formats.streaming.autoloader import IncrementalFileSource

    src, state = cluster_tmp_path / "src", cluster_tmp_path / "state"
    src.mkdir()
    _land(src, 0)

    # A source that discovers the pass and then dies before anything is published.
    doomed = IncrementalFileSource(str(src), "parquet", state_dir=str(state))
    assert len(doomed.discover()) == 3
    del doomed

    # The restart re-offers every file: nothing was recorded, because nothing was published.
    survivor = IncrementalFileSource(str(src), "parquet", state_dir=str(state))
    assert sum(b.num_rows for b in survivor.iter_batches()) == 30

    # And now that the pass *has* been consumed, it is durable — no second helping.
    assert IncrementalFileSource(str(src), "parquet", state_dir=str(state)).discover() == []


def test_distributed_result_matches_single_node(cluster_tmp_path):
    src = cluster_tmp_path / "src"
    state_d, state_s = cluster_tmp_path / "sd", cluster_tmp_path / "ss"
    dist_out, single_out = cluster_tmp_path / "dist", cluster_tmp_path / "single"
    ck_d, ck_s = cluster_tmp_path / "ckd", cluster_tmp_path / "cks"
    src.mkdir()
    for batch in range(2):
        _land(src, batch, files=4)

    keep = lambda ds: ds.filter(bt.col("id") % 3 == 0)  # noqa: E731
    _stream(src, state_d, dist_out, ck_d, workers=4, plan=keep)
    bt.read.files_incremental(str(src), "parquet", state_dir=str(state_s)).pipe(keep).write(
        str(single_out), format="delta", trigger=bt.Trigger.available_now(), checkpoint=str(ck_s)
    ).await_termination()

    assert _ids(dist_out) == _ids(single_out)


def test_distributed_streaming_aggregate_merges_worker_partials(cluster_tmp_path):
    """A streaming aggregation fans out as `partial` and merges with `combine`.

    Each worker aggregates only its share of the epoch and returns a partial state — small,
    bounded by the group count — which the driver combines into the running result. The
    answer must be the one a single node computes, because it is the same mergeable operator
    (`partial → combine → finalize`), not a second implementation of it.
    """
    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()
    _land(src, 0, files=4)

    agg = lambda ds: (  # noqa: E731
        ds.with_columns(bucket=bt.col("id") % 4).group_by("bucket").agg(n=bt.col("id").count())
    )
    _stream(src, state, out, ckpt, workers=4, plan=agg, trigger=bt.Trigger.available_now())

    got = bt.read(str(out), format="delta").to_pydict()
    truth = agg(bt.read(str(src), format="parquet")).to_pydict()
    assert sorted(zip(got["bucket"], got["n"], strict=True)) == sorted(
        zip(truth["bucket"], truth["n"], strict=True)
    )


def test_a_continuous_stream_spans_arrivals_and_stops_on_demand(cluster_tmp_path):
    """One long-running query, several epochs — an idle moment is not the end of a stream.

    This is what makes it *continuous* rather than a drain re-run by hand: the query stays
    up across a lull, picks up the next arrival as its own micro-batch, and commits it as
    its own transaction.
    """

    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()
    _land(src, 0, files=2)

    ds = bt.read.files_incremental(str(src), "parquet", state_dir=str(state))
    query = ds.write(
        str(out),
        format="delta",
        trigger=bt.Trigger.processing_time(0.05),
        checkpoint=str(ckpt),
        distributed=True,
        num_workers=2,
    )
    try:
        _wait_for(lambda: len(query.recent_progress) >= 1)
        _land(src, 1, files=2)  # a second arrival, while the same query is still running
        _wait_for(lambda: len(query.recent_progress) >= 2)
    finally:
        query.stop()

    assert not query.is_active
    assert _commits(out) == 2, "each arrival should be its own transaction"
    assert _ids(out) == sorted(i for b in range(2) for i in range(b * 1000, b * 1000 + 20))


def _wait_for(predicate, timeout: float = 30.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting for the stream to make progress")


def test_distributed_streaming_to_iceberg_is_refused_not_downgraded(cluster_tmp_path):
    """Iceberg has no transaction-id check, so a replay there would duplicate rows."""
    src, state = cluster_tmp_path / "src", cluster_tmp_path / "state"
    src.mkdir()
    _land(src, 0, files=1)

    ds = bt.read.files_incremental(str(src), "parquet", state_dir=str(state))
    with pytest.raises(PlanError, match="transaction-id check"):
        ds.write(
            str(cluster_tmp_path / "ice"),
            format="iceberg",
            trigger=bt.Trigger.processing_time(0),
            distributed=True,
        )


class _Killed(RuntimeError):
    """Stands in for the driver dying: not a transient fault, so nothing retries it."""


def test_a_crash_before_the_commit_loses_no_epoch_of_a_stateful_stream(
    cluster_tmp_path, monkeypatch
):
    """The epoch's files are acknowledged after its commit, never at its publish.

    The runner acknowledged them at the end of `publish`, before the engine wrote the fold's
    state and the commit. A crash between the two restarted from the previous commit with the
    epoch's files already forgotten, so the fold resumed without that epoch: the next
    snapshot undercounted, and kept undercounting for the life of the stream.
    """
    from batcher.io.formats.streaming.checkpoint.store import CheckpointStore
    from batcher.io.formats.streaming.seen_store import SeenStore

    src = cluster_tmp_path / "src"
    src.mkdir()
    _land(src, 0, files=4)

    def stream(name: str):
        ds = bt.read.files_incremental(
            str(src),
            "parquet",
            state_dir=str(cluster_tmp_path / f"{name}-state"),
            max_files_per_trigger=2,
        )
        agg = ds.with_columns(bucket=bt.col("id") % 4).group_by("bucket")
        return agg.agg(n=bt.col("id").count()).write(
            str(cluster_tmp_path / f"{name}-tbl"),
            format="delta",
            trigger=bt.Trigger.available_now(),
            checkpoint=str(cluster_tmp_path / f"{name}-ckpt"),
            distributed=True,
            num_workers=2,
        )

    def rows(name: str) -> list[tuple]:
        got = bt.read(str(cluster_tmp_path / f"{name}-tbl"), format="delta").to_pydict()
        return sorted(zip(got["bucket"], got["n"], strict=True))

    real_commit = CheckpointStore.commit

    def commit(self, batch_id, sink_token=None):
        if batch_id == 1:  # the second epoch: published, never committed
            raise _Killed
        real_commit(self, batch_id, sink_token)

    stream("ref").await_termination()
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointStore, "commit", commit)
        with pytest.raises(_Killed):
            stream("run").await_termination()
    listed = sorted(str(p) for p in src.glob("*.parquet"))
    store = SeenStore(str(cluster_tmp_path / "run-state" / "parquet_seen.sqlite"))
    try:
        acknowledged = set(listed) - set(store.unseen(listed))
    finally:
        store.close()
    assert acknowledged == set(listed[:2])  # the committed epoch's files, and only those

    # More files land before either run resumes, so the next snapshot reads the fold.
    _land(src, 1, files=2)
    stream("ref").await_termination()
    stream("run").await_termination()
    assert rows("run") == rows("ref")
    assert rows("ref")[-1] == (3, 15)  # the fold really carried every epoch


def test_empty_files_do_not_end_a_capped_distributed_drain(cluster_tmp_path):
    """A pass of files without rows says nothing about the backlog behind it."""
    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()
    pq.write_table(pa.table({"id": pa.array([], type=pa.int64())}), str(src / "a-empty.parquet"))
    _land(src, 1)
    ds = bt.read.files_incremental(
        str(src), "parquet", state_dir=str(state), max_files_per_trigger=1
    )
    ds.write(
        str(out),
        format="delta",
        trigger=bt.Trigger.available_now(),
        checkpoint=str(ckpt),
        distributed=True,
        num_workers=2,
    ).await_termination()
    assert _ids(out) == [1000 + i for i in range(30)]


def test_a_worker_lost_in_the_first_epoch_loses_no_file(cluster_tmp_path, monkeypatch):
    """Nothing is committed yet, so the source itself has to go back to where it started."""
    from batcher._internal.errors import ResourceError
    from batcher.dist.streaming.microbatch import DistributedRunner

    src, state, out, ckpt = (cluster_tmp_path / n for n in ("src", "state", "tbl", "ckpt"))
    src.mkdir()
    _land(src, 0)
    real, failed = DistributedRunner._fan_out, []

    def flaky(self, batch_id, splits):
        if not failed:
            failed.append(batch_id)
            raise ResourceError("worker lost")
        return real(self, batch_id, splits)

    monkeypatch.setattr(DistributedRunner, "_fan_out", flaky)
    _stream(src, state, out, ckpt, workers=2)
    assert failed
    assert _ids(out) == list(range(30))
