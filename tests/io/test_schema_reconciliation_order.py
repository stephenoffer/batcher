"""Reconciling files' schemas depends on which types they hold, never on the order they sort in.

Review action IO05. `schema_mode="union"` folds each column's types pairwise in file order,
and the type lattice is not associative: a boolean meets an integer at ``int64`` and an
``int64`` meets a decimal, but a boolean has no cast into a decimal. So ``bool, int64,
decimal`` reconciled to a decimal the boolean file could not be read as, while ``bool,
decimal, int64`` refused; and with a boolean, an integer and a float, some orders refused
what others read. The fold is now checked against every file's type, so an outcome is a
function of the set of types, and a refusal names the files and the field path.
"""

from __future__ import annotations

import decimal
import itertools
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import SchemaError
from batcher.io.schema import unify_schemas

pytestmark = pytest.mark.integration

_TYPES = [
    pa.null(),
    pa.bool_(),
    pa.int8(),
    pa.int64(),
    pa.uint64(),
    pa.float32(),
    pa.float64(),
    pa.decimal128(10, 2),
    pa.decimal128(38, 0),
    pa.date32(),
    pa.timestamp("ms"),
    pa.timestamp("us", "UTC"),
    pa.string(),
    pa.large_string(),
    pa.list_(pa.int32()),
    pa.dictionary(pa.int32(), pa.string()),
    pa.struct([("a", pa.int32())]),
    pa.struct([("a", pa.float64()), ("b", pa.bool_())]),
]


def _outcome(types: tuple[pa.DataType, ...]) -> str:
    try:
        schema = unify_schemas([pa.schema([pa.field("c", t)]) for t in types], mode="union")
    except SchemaError:
        return "refused"
    return str(schema.field("c").type)


@pytest.mark.parametrize("size", [2, 3])
def test_no_set_of_types_reconciles_differently_in_another_order(size):
    differ = []
    for group in itertools.combinations(_TYPES, size):
        outcomes = {_outcome(order) for order in itertools.permutations(group)}
        if len(outcomes) > 1:
            differ.append(([str(t) for t in group], sorted(outcomes)))
    assert differ == []


def _files(tmp_path: Path, arrays: list[pa.Array], order: tuple[int, ...]) -> Path:
    """One Parquet file per array, named so they sort in `order`."""
    directory = tmp_path / "-".join(map(str, order))
    directory.mkdir()
    for rank, index in enumerate(order):
        pq.write_table(pa.table({"c": arrays[index]}), str(directory / f"part-{rank}.parquet"))
    return directory


def test_a_boolean_an_integer_and_a_float_read_alike_in_every_order(tmp_path):
    arrays = [pa.array([True]), pa.array([7], pa.int64()), pa.array([2.5])]
    for order in itertools.permutations(range(3)):
        got = bt.read.parquet(str(_files(tmp_path, arrays, order)), schema_mode="union").collect()
        assert got.schema.field("c").type == pa.float64()
        assert sorted(got.column("c").to_pylist()) == [1.0, 2.5, 7.0]


def test_a_boolean_an_integer_and_a_decimal_are_refused_in_every_order(tmp_path):
    arrays = [
        pa.array([True]),
        pa.array([7], pa.int64()),
        pa.array([decimal.Decimal("1.25")], pa.decimal128(10, 2)),
    ]
    for order in itertools.permutations(range(3)):
        directory = _files(tmp_path, arrays, order)
        with pytest.raises(SchemaError, match="column 'c'") as raised:
            bt.read.parquet(str(directory), schema_mode="union").collect()
        assert f"part-{order.index(0)}.parquet" in str(raised.value)  # the boolean file


def test_a_refusal_names_both_files_and_the_field_path(tmp_path):
    directory = tmp_path / "nested"
    directory.mkdir()
    left = pa.table({"s": pa.array([{"a": 1, "b": "x"}])})
    right = pa.table({"s": pa.array([{"a": "one", "b": "y"}])})
    pq.write_table(left, str(directory / "early.parquet"))
    pq.write_table(right, str(directory / "late.parquet"))
    with pytest.raises(SchemaError) as raised:
        bt.read.parquet(str(directory), schema_mode="union").collect()
    message = str(raised.value)
    assert "'s.a'" in message
    assert "early.parquet" in message and "late.parquet" in message
