"""Bug-hunt regressions for the Arrow -> NumPy / torch conversion path (ml/converters, ml/loader).

The defect: a fixed-size-list column with a NULL row was flattened with
``pa.Array.flatten()``, which *drops* the null row's slot entirely. The reshape
``(-1, width)`` then produced fewer rows than the batch, silently misaligning that
column against its sibling columns (a feature row sliding out from under its label) —
data corruption for ML training. The offset-aware child slice keeps every row and
surfaces a null row as NaN.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pyarrow as pa
import pytest

from batcher.io.formats.ml.tensor import tensor_rows
from batcher.ml.converters import _column_to_numpy, to_numpy_batches


def _fsl(values: list, width: int, dtype: pa.DataType) -> pa.Array:
    return pa.array(values, type=pa.list_(dtype, width))


def test_fixed_size_list_null_row_keeps_row_count() -> None:
    # A null row in the middle must not shrink the column.
    arr = _fsl([[1.0, 2.0, 3.0], None, [7.0, 8.0, 9.0]], 3, pa.float32())
    out = _column_to_numpy(arr)
    assert out.shape == (3, 3)
    assert np.isnan(out[1]).all()
    np.testing.assert_array_equal(out[0], np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(out[2], np.array([7.0, 8.0, 9.0], dtype=np.float32))


def test_fixed_size_list_null_row_stays_aligned_with_siblings() -> None:
    # This is the corruption: feature column and label column must have the same length,
    # and each feature row must still correspond to its own label.
    feat = _fsl([[1, 2], None, [5, 6]], 2, pa.int64())
    lab = pa.array([10, 20, 30], type=pa.int64())
    batch = pa.record_batch({"feat": feat, "label": lab})
    d = next(to_numpy_batches([batch]))
    assert d["feat"].shape[0] == d["label"].shape[0] == 3
    # The label at the null-feature position is preserved (not shifted onto row 2's feature).
    np.testing.assert_array_equal(d["label"], np.array([10, 20, 30]))
    np.testing.assert_array_equal(d["feat"][0], np.array([1.0, 2.0]))
    np.testing.assert_array_equal(d["feat"][2], np.array([5.0, 6.0]))


def test_fixed_size_list_sliced_batch_respects_offset() -> None:
    # A sliced (offset) fixed-size-list column must read its own rows, not the buffer head.
    arr = _fsl([[1, 2], [3, 4], [5, 6], [7, 8]], 2, pa.int64())
    out = _column_to_numpy(arr.slice(2, 2))
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, np.array([[5, 6], [7, 8]]))


def test_fixed_size_list_no_nulls_preserves_integer_dtype() -> None:
    arr = _fsl([[1, 2], [3, 4]], 2, pa.int64())
    out = _column_to_numpy(arr)
    assert out.dtype.kind == "i"
    np.testing.assert_array_equal(out, np.array([[1, 2], [3, 4]]))


# --- a null row of a fixed-shape-tensor column ---------------------------------------------
#
# A failed image decode is a null tensor row. `to_numpy_ndarray` does not mask it: PyArrow 24
# returns the row's raw storage, so the model received an all-zero picture, and PyArrow 26
# refuses the column. Every test below asserts the same values under both.


def _tensor(rows: list, shape: list[int], dtype: pa.DataType) -> pa.Array:
    storage = pa.array(rows, type=pa.list_(dtype, int(np.prod(shape))))
    return pa.ExtensionArray.from_storage(pa.fixed_shape_tensor(dtype, shape), storage)


def test_a_null_tensor_row_is_nan_not_its_storage() -> None:
    arr = _tensor([[1, 2, 3, 4], None, [5, 6, 7, 8]], [2, 2], pa.uint8())
    with pytest.warns(UserWarning, match="float64 with NaN"):
        out = _column_to_numpy(arr)
    assert out.shape == (3, 2, 2)
    assert out.dtype == np.float64
    assert np.isnan(out[1]).all()
    np.testing.assert_array_equal(out[[0, 2]], [[[1, 2], [3, 4]], [[5, 6], [7, 8]]])


def test_a_float_tensor_keeps_its_dtype_beside_a_null_row() -> None:
    arr = _tensor([None, [0.5, 1.5]], [2], pa.float32())
    with pytest.warns(UserWarning, match="become NaN"):
        out = _column_to_numpy(arr)
    assert out.dtype == np.float32
    assert np.isnan(out[0]).all()
    assert out[1].tolist() == [0.5, 1.5]


def test_an_all_null_tensor_column_keeps_its_shape() -> None:
    with pytest.warns(UserWarning):
        out = _column_to_numpy(_tensor([None, None], [2, 3], pa.uint8()))
    assert out.shape == (2, 2, 3)
    assert np.isnan(out).all()


def test_tensor_rows_puts_none_where_a_row_is_null() -> None:
    first = _tensor([[1, 2], None], [2], pa.uint8())
    rows = tensor_rows(pa.chunked_array([first, _tensor([[3, 4]], [2], pa.uint8())]))
    assert rows[1] is None
    assert [rows[0].tolist(), rows[2].tolist()] == [[1, 2], [3, 4]]


def test_a_null_image_tensor_has_no_digest_and_no_image() -> None:
    pytest.importorskip("PIL")
    from batcher.ml.llm.requests import _decode_image_inputs, _image_digests

    pixels = _tensor([[9] * 12, None], [2, 2, 3], pa.uint8())
    digests = _image_digests(pa.record_batch({"img": pixels}), "img")
    assert digests == [hashlib.sha256(bytes([9] * 12)).hexdigest(), None]
    images = _decode_image_inputs(pixels)
    assert images[1] is None
    assert images[0].size == (2, 2)


def test_an_undecodable_image_reaches_numpy_as_nan_not_black() -> None:
    import batcher as bt
    from batcher.plan.expr_ir.image import _PNG_1X1

    ds = bt.from_pydict({"img": [_PNG_1X1, b"\xff\xd8\xff not a jpeg"]})
    tensors = ds.select(t=bt.col("img").image.to_tensor(1, 1, device="cpu"))
    assert tensors.to_arrow().column("t").null_count == 1  # the corrupt one decodes to null
    with pytest.warns(UserWarning, match="float64 with NaN"):
        [batch] = list(tensors.iter_batches(batch_format="numpy"))
    assert np.isnan(batch["t"][1]).all()
    assert not np.isnan(batch["t"][0]).any()
