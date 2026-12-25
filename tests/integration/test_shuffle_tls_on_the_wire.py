"""Distributed queries run with the shuffle's TLS on, in every process that dials a worker.

`tests/unit/test_flight_endpoint.py` pins one server and one client. A query has several kinds
of client (fleet workers, the stages of a streamed pipeline, plain write tasks, the driver) and
each has to load the certificates for itself, so these run the queries that use each kind.

Equal rows alone would not show that anything was encrypted: a query that ignored the setting
end to end returns the same ones. So each shape also runs with a server name no certificate
carries, which only a client that really verifies its peer refuses.
"""

from __future__ import annotations

import dataclasses

import pytest

import batcher as bt
from _ray_cluster import ray_session_fixture
from _tls_certs import shuffle_tls
from batcher._internal.errors import BatcherError
from batcher.config import Config, config_context

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

_ray_session = ray_session_fixture(2)


def _source():
    return bt.from_pydict({"id": list(range(400)), "k": [i % 7 for i in range(400)]})


def _collected(tmp_path):
    ds = _source().group_by("k").agg(s=bt.col("id").sum())
    return ds, ds.collect(distributed=True, num_workers=2)


def _written(tmp_path):
    """Each write task reads a bucket straight from the worker still holding it."""
    ds = _source().group_by("k").agg(s=bt.col("id").sum())
    ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=2)
    return ds, bt.read.parquet(str(tmp_path / "out")).collect(distributed=False)


def _streamed(tmp_path):
    """Three stages, so a relay both serves and fetches.

    The functions are local, so Ray ships them by value: a worker on another machine cannot
    import this module.
    """

    def double(batch):
        d = batch.to_pydict()
        return {**d, "y": [v * 2 for v in d["id"]]}

    class AddOne:
        def __call__(self, batch):
            d = batch.to_pydict()
            return {**d, "y": [v + 1 for v in d["y"]]}

    class Negate:
        def __call__(self, batch):
            d = batch.to_pydict()
            return {**d, "y": [-v for v in d["y"]]}

    ds = _source().map_batches(double).map_batches(AddOne).map_batches(Negate)
    return ds, ds.collect(distributed=True, num_workers=2)


@pytest.fixture
def secured(tmp_path):
    """A config context whose shuffle must be encrypted; takes the server name to verify."""
    tls = shuffle_tls(tmp_path)

    def _context(server_name: str = tls.server_name):
        base = Config()
        return config_context(
            base.replace(
                distributed=dataclasses.replace(
                    base.distributed,
                    transport="flight",
                    shared_memory_transfer=False,
                    require_secure_shuffle=True,
                    recovery_max_attempts=1,
                    tls=dataclasses.replace(tls, server_name=server_name),
                )
            )
        )

    return _context


@pytest.mark.parametrize("run", [_collected, _written, _streamed])
def test_the_query_answers_over_tls(secured, tmp_path, run):
    with secured():
        ds, got = run(tmp_path)
    rows = sorted(map(repr, got.to_pylist()))
    assert rows == sorted(map(repr, ds.collect(distributed=False).to_pylist()))


@pytest.mark.parametrize("run", [_collected, _written, _streamed])
def test_a_peer_whose_certificate_names_someone_else_is_refused(secured, tmp_path, run):
    with secured("someone.else"), pytest.raises(BatcherError):
        run(tmp_path)


def test_a_fleet_warmed_by_an_unsecured_query_is_not_reused(secured, tmp_path):
    from batcher.dist.fleet import _fleet

    base = Config()
    plain = base.replace(distributed=dataclasses.replace(base.distributed, transport="flight"))
    with config_context(plain):
        _, before = _collected(tmp_path)
    unsecured = _fleet._SESSION
    assert unsecured is not None, "the first query left no warm fleet to reuse"
    with secured():
        _, after = _collected(tmp_path)
    assert sorted(map(repr, after.to_pylist())) == sorted(map(repr, before.to_pylist()))
    assert _fleet._SESSION is not unsecured
