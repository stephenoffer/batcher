"""A shuffle fleet started with no configured token refuses a Flight client that lacks it.

`tests/unit/test_shuffle_token_default.py` pins what the driver ships each worker. This
module pins what that buys on the wire, against a real Ray fleet: a bucket left on a worker
is refused to an anonymous Flight client and served to one presenting the fleet's secret,
and every reader the engine itself runs (worker peers and the driver) still gets its rows.

Two settings are pinned so the token is actually on the path being measured. `transport` is
`"flight"` because `"auto"` picks the disk shuffle on a one-node cluster, where no Flight
server exists. `shared_memory_transfer` is off because same-node peers otherwise read each
other's buckets through `/dev/shm` and never present a token at all.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _ray_cluster import ray_session_fixture
from batcher._internal.errors import FatalShuffleError
from batcher.config import Config, config_context

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

WORKERS = 2

_ray_session = ray_session_fixture(WORKERS)


@pytest.fixture
def default_token_over_flight(monkeypatch):
    """No configured token, every shuffle on Flight, no same-node shortcut around it."""
    monkeypatch.delenv("BATCHER_SHUFFLE_TOKEN", raising=False)
    base = Config()
    assert base.distributed.shuffle_token is None
    cfg = dataclasses.replace(
        base,
        distributed=dataclasses.replace(
            base.distributed, transport="flight", shared_memory_transfer=False
        ),
    )
    with config_context(cfg):
        yield


def _facts() -> pa.Table:
    rng = np.random.default_rng(11)
    n = 100_000
    return pa.table({"k": rng.integers(0, 40, n), "v": rng.integers(0, 1000, n).astype("int64")})


def _dims() -> pa.Table:
    return pa.table({"k": list(range(40)), "label": [f"L{i}" for i in range(40)]})


def _rows(table: pa.Table) -> list[tuple]:
    return sorted(zip(*table.to_pydict().values(), strict=True))


def test_a_default_fleet_refuses_a_fetch_without_its_token(default_token_over_flight):
    from batcher.carbonite.transfer.server import ShuffleClient
    from batcher.dist import execute_distributed
    from batcher.dist.fleet.plan_id import query_shuffle_scope

    ds = bt.from_arrow(_facts()).group_by("k").agg(s=bt.col("v").sum())
    # The query's scope is held open across the reads, as the adaptive loop holds it across
    # its stages: closing it evicts every bucket the query published.
    with query_shuffle_scope():
        result = execute_distributed(
            ds._plan, ds._sources, num_workers=WORKERS, transport="flight", materialize=False
        )
        try:
            splits = [s for s in result.splits() if s.rows]
            assert splits, "the stage left no bucket on the fleet to probe"
            client = ShuffleClient()
            for split in splits:
                with pytest.raises(FatalShuffleError, match="token"):
                    client.fetch(split.addr, split.ticket, required=True)
                # The same client, the same bucket, with the fleet's secret: served in full.
                got = client.fetch(split.addr, split.ticket, token=split.token, required=True)
                assert sum(b.num_rows for b in got) == split.rows
            # The driver has no shuffle session, so this is the read that presents the
            # split's own token.
            got_rows = _rows(pa.Table.from_batches(result.read(), schema=result.schema()))
            assert got_rows == _rows(ds.collect(distributed=False))
        finally:
            result.cleanup()


def test_a_shuffle_under_the_default_token_matches_single_node(
    default_token_over_flight, monkeypatch
):
    """Every worker fetches every other worker's buckets over Flight here, so one worker
    that had not been handed the fleet's secret would fail the query."""
    import batcher.dist.flight_aggregate as flight_aggregate

    flight_stages: list[bool] = []
    run_stage = flight_aggregate.execute_aggregate_flight

    def _counted(*args, **kwargs):
        flight_stages.append(True)
        return run_stage(*args, **kwargs)

    monkeypatch.setattr(flight_aggregate, "execute_aggregate_flight", _counted)

    def q():
        facts = bt.from_arrow(_facts())
        return (
            facts.join(bt.from_arrow(_dims()), on="k")
            .group_by("label")
            .agg(s=bt.col("v").sum(), n=bt.count())
        )

    single = q().collect(distributed=False)
    distributed = q().collect(distributed=True, num_workers=WORKERS, transport="flight")
    assert flight_stages, "the query never reached the Flight shuffle"
    assert distributed.num_rows == 40
    assert _rows(distributed) == _rows(single)


def test_streaming_a_fleet_resident_result_back_presents_its_token(
    default_token_over_flight, monkeypatch
):
    """`iter_batches(distributed=True)` leaves each reducer's bucket on the fleet and reads
    them one at a time from the driver, which holds no shuffle session, so every read
    presents the token its split carries or the holder refuses it."""
    from batcher.dist.fleet import FlightFetchSplit

    reads: list[str] = []
    read = FlightFetchSplit.read

    def _counted(self, projection=None):
        reads.append(self.addr)
        return read(self, projection)

    monkeypatch.setattr(FlightFetchSplit, "read", _counted)
    q = lambda: bt.from_arrow(_facts()).group_by("k").agg(s=bt.col("v").sum())  # noqa: E731
    batches = list(q().iter_batches(distributed=True, num_workers=WORKERS, transport="flight"))
    assert reads, "the buckets were not read from the fleet by the driver"
    assert _rows(pa.Table.from_batches(batches)) == _rows(q().collect(distributed=False))
