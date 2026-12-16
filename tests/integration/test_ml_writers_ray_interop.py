"""Ray Data reads what Batcher's NumPy, WebDataset and TFRecord writers produce.

These writers exist so a Ray Data pipeline can move onto Batcher without changing what lands
on disk, so the check that matters is Ray reading the files back. It starts a private local Ray
instance once for the module (about twenty seconds) and leaves an instance someone else started
untouched. Ray is optional for Batcher, so the module skips cleanly without it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import batcher as bt
from _ray_cluster import init_test_ray, shutdown_test_ray

pytestmark = pytest.mark.integration

ray = pytest.importorskip("ray")
ray_data = pytest.importorskip("ray.data")


@pytest.fixture(scope="module", autouse=True)
def _local_ray():
    # The shared helper, not a hand-rolled `ray.init(num_cpus=2)`: on a real cluster that
    # call is refused ("When connecting to an existing cluster, num_cpus and num_gpus must
    # not be provided"), which errored all three tests on a 3-node Anyscale run.
    started = init_test_ray(2)
    yield
    shutdown_test_ray(started)


def test_ray_reads_a_numpy_file_as_the_same_rows(tmp_path):
    array = np.arange(6, dtype=np.float32).reshape(3, 2)
    out = str(tmp_path / "x.npy")
    bt.from_numpy(array).write.numpy(out)
    rows = ray_data.read_numpy(out).take_all()
    got = np.stack([row["data"] for row in rows])
    np.testing.assert_array_equal(got, array)
    assert got.dtype == np.float32


def test_ray_reads_webdataset_samples_with_missing_members(tmp_path):
    out = str(tmp_path / "shard.tar")
    bt.from_pydict({"__key__": ["a", "b"], "txt": ["hi", None], "cls": [3, 4]}).write.webdataset(
        out
    )
    rows = sorted(
        ray_data.read_webdataset(out, decoder=None).take_all(), key=lambda r: r["__key__"]
    )
    assert [(r["__key__"], r["cls"]) for r in rows] == [("a", b"3"), ("b", b"4")]
    assert rows[0]["txt"] == b"hi"
    # The null wrote no `b.txt` member. Ray reports an absent member as None from 2.61 and
    # as NaN before it; a member Batcher wrote, even an empty one, would come back as bytes.
    absent = rows[1]["txt"]
    assert absent is None or (isinstance(absent, float) and math.isnan(absent)), absent


def test_ray_parses_tfrecord_examples_into_typed_columns(tmp_path):
    try:
        import google_crc32c  # noqa: F401
    except ImportError:
        pytest.importorskip("crc32c")
    # Ray Data parses each record as a `tf.train.Example`, which it imports from TensorFlow
    # inside the read task (`TFRecordDatasource._read_stream`); without it the read fails on
    # the worker rather than at import, so the guard has to be explicit.
    pytest.importorskip("tensorflow", reason="ray.data.read_tfrecords parses with TensorFlow")
    out = str(tmp_path / "t.tfrecord")
    ds = bt.from_pydict({"label": [1, None], "text": ["x", "y"], "score": [0.5, 1.5]})
    ds.write.tfrecord(out)
    rows = ray_data.read_tfrecords(out).take_all()
    assert sorted(rows, key=lambda r: r["text"]) == [
        {"label": 1, "text": b"x", "score": 0.5},
        {"label": None, "text": b"y", "score": 1.5},
    ]
