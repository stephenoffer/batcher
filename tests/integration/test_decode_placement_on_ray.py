"""Decode placement windows saved from 32 Ray workers at once each count once (AI01).

`tests/unit/test_learned_observation_merge.py` holds `placement` to the cluster store's
semantics through a stand-in. This holds it to Ray's own: put-if-absent, prefix listing and
delete in the cluster's key-value store, written from worker processes.

The store is read where it is written: under the namespace the workers saved to, and recalled
from a worker. The test process is not a stand-in for the workers' machine class, because
`tests/conftest.py::_isolate_host_hardware` hides the host's RDMA ports from it and nothing
hides them from a Ray worker. On a host that has ports, such as a GitHub runner, the two
fingerprints differ and the test process looks in a namespace no worker wrote to.
"""

from __future__ import annotations

import os

import pytest

from batcher.ml.decode import placement


@pytest.fixture
def ray():
    ray = pytest.importorskip("ray")
    started = not ray.is_initialized()
    if started:
        ray.init(num_cpus=4, include_dashboard=False, logging_level="ERROR")
    yield ray
    if started:
        ray.shutdown()


def test_thirty_two_workers_saving_and_replaying_windows_each_count_once(ray):
    from ray.experimental import internal_kv

    @ray.remote
    def stage(key: str) -> tuple[str, str]:
        from batcher.ml.decode import placement

        window = placement._window("host", 1e-3)
        placement._record(key, window)
        placement._record(key, window)  # the same window, saved again
        return window, placement._namespace()

    @ray.remote
    def recall(key: str) -> dict:
        from batcher.ml.decode import placement

        return placement._recall(key)

    key = f"ai01-{os.urandom(4).hex()}"
    prefixes: set[bytes] = set()
    try:
        saved = ray.get([stage.remote(key) for _ in range(32)])
        windows = [window for window, _ in saved]
        namespaces = {namespace for _, namespace in saved}
        prefixes = {f"{namespace}/{key}/".encode() for namespace in namespaces}
        assert len(namespaces) == 1, namespaces
        assert len(set(windows)) == 32
        (prefix,) = prefixes
        assert len(internal_kv._internal_kv_list(prefix)) == 32, "not saved in the cluster store"
        got = ray.get(recall.remote(key))
        assert got == placement._folded(windows)
        assert got["host"]["n"] == pytest.approx(sum(0.975**k for k in range(32)))
    finally:
        for prefix in prefixes:
            for name in internal_kv._internal_kv_list(prefix):
                internal_kv._internal_kv_del(name)
