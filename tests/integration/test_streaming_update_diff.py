"""`update` mode emits a row only when its value changed since the last trigger.

The changed rows are found by anti-joining each result against the previous one over every
column, and an Arrow join never matches a NULL. So a group whose key or aggregate was NULL
compared unequal to itself and was re-sent on every trigger, although nothing about it
changed: the guide promises "only the result rows whose value changed". The comparison is
now null-safe. NULL equals NULL, every NaN equals every NaN, and -0.0 equals 0.0, while a
NULL still differs from a zero, an empty string or False.

A result column the comparison cannot key on, a list or a struct, keeps the documented
fallback: the whole result is emitted, as `complete` would. Emitting more than changed is
wasteful; emitting less would lose an update.
"""

from __future__ import annotations

import math
import struct

import pyarrow as pa
import pytest

import batcher as bt
from batcher.core.streaming_query.processors import _rows_not_in

pytestmark = pytest.mark.integration

_SCHEMA = pa.schema([("k", pa.string()), ("v", pa.float64())])


def _emissions(epochs: list[dict], build) -> list[list[tuple]]:
    """Each micro-batch's `update` emission, as sorted rows, one micro-batch per epoch."""
    batches = [pa.record_batch(epoch, schema=_SCHEMA) for epoch in epochs]
    stream = bt.from_batches(lambda: iter(batches), _SCHEMA, bounded=False)
    seen: list[list[tuple]] = []

    def collect(table: pa.Table, _batch_id: int) -> None:
        rows = zip(*table.to_pydict().values(), strict=True)
        seen.append(sorted(rows, key=repr))

    query = build(stream).write.for_each_batch(
        collect, trigger=bt.Trigger.available_now(), output_mode="update"
    )
    query.await_termination()
    return seen


def _sum_by_k(ds):
    return ds.group_by("k").agg(s=bt.col("v").sum())


def test_an_unchanged_null_key_group_is_not_sent_again():
    epochs = [
        {"k": [None, "a"], "v": [1.0, 1.0]},
        {"k": ["a"], "v": [1.0]},
        {"k": [None], "v": [5.0]},
    ]
    first, second, third = _emissions(epochs, _sum_by_k)
    assert first == [("a", 1.0), (None, 1.0)]
    assert second == [("a", 2.0)]
    # A changed null-key group appears, exactly once.
    assert third == [(None, 6.0)]


@pytest.mark.parametrize("value", [None, math.nan], ids=["null", "nan"])
def test_an_unchanged_group_with_a_null_or_nan_aggregate_is_not_sent_again(value):
    epochs = [{"k": ["a", "b"], "v": [1.0, value]}, {"k": ["a"], "v": [1.0]}]
    first, second = _emissions(epochs, _sum_by_k)
    assert len(first) == 2
    assert second == [("a", 2.0)]


def test_a_null_typed_output_column_does_not_break_the_diff():
    """A column of Arrow type `null` cannot be a join key at all; the diff used to raise."""
    epochs = [{"k": ["a", "b"], "v": [1.0, 2.0]}, {"k": ["a"], "v": [1.0]}]
    first, second = _emissions(epochs, lambda ds: _sum_by_k(ds).with_columns(z=bt.lit(None)))
    assert first == [("a", 1.0, None), ("b", 2.0, None)]
    assert second == [("a", 2.0, None)]


def test_a_nested_output_is_emitted_whole_every_trigger():
    """The documented fallback: a list column cannot be keyed on, so `update` acts as
    `complete` and re-sends every group, the unchanged null-key group included."""
    epochs = [{"k": [None, "a"], "v": [1.0, 1.0]}, {"k": ["a"], "v": [2.0]}]
    first, second = _emissions(epochs, lambda ds: ds.group_by("k").agg(vs=bt.col("v").array_agg()))
    assert {row[0] for row in first} == {None, "a"}
    assert {row[0] for row in second} == {None, "a"}


def test_every_group_still_converges_on_duckdbs_answer():
    """Sending fewer rows must not lose one: the last value per key is the batch answer."""
    duckdb = pytest.importorskip("duckdb")
    epochs = [
        {"k": [None, "a", "b"], "v": [1.0, 1.0, None]},
        {"k": ["a"], "v": [2.0]},
        {"k": [None, "c"], "v": [5.0, math.nan]},
        {"k": ["a"], "v": [-1.0]},
    ]
    last: dict = {}
    for emission in _emissions(epochs, _sum_by_k):
        last.update(emission)
    con = duckdb.connect()
    con.register(
        "whole", pa.Table.from_batches([pa.record_batch(e, schema=_SCHEMA) for e in epochs])
    )
    oracle = con.sql("SELECT k, sum(v) AS s FROM whole GROUP BY k").fetchall()
    assert repr(sorted(last.items(), key=repr)) == repr(sorted(oracle, key=repr))


# --- the comparison itself, pinned value by value -----------------------------


def _changed(previous: list, current: list, dtype: pa.DataType) -> list:
    table = lambda values: pa.table({"x": pa.array(values, dtype)})  # noqa: E731
    return _rows_not_in(table(current), table(previous)).column("x").to_pylist()


_OTHER_NAN = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]


def test_equal_values_compare_equal_whatever_their_spelling():
    assert _changed([None], [None], pa.float64()) == []
    assert _changed([math.nan], [_OTHER_NAN], pa.float64()) == []
    assert _changed([-0.0], [0.0], pa.float64()) == []
    assert _changed([None], [None], pa.null()) == []


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (pa.int64(), 0),
        (pa.float64(), 0.0),
        (pa.string(), ""),
        (pa.binary(), b""),
        (pa.bool_(), False),
    ],
    ids=lambda p: str(p),
)
def test_a_null_never_matches_the_value_a_naive_fill_would_give_it(dtype, value):
    assert _changed([value], [None], dtype) == [None]
    assert _changed([None], [value], dtype) == [value]


def test_a_dictionary_column_compares_by_value():
    dtype = pa.dictionary(pa.int32(), pa.string())
    previous = pa.table({"x": pa.array(["a", None, "b"]).dictionary_encode()})
    current = pa.table({"x": pa.array([None, "c", "a"]).dictionary_encode()})
    assert current.schema.field("x").type == dtype
    assert _rows_not_in(current, previous).column("x").to_pylist() == ["c"]


@pytest.mark.parametrize("restore", ["snapshot", "chain"])
def test_the_first_trigger_after_a_restart_sends_only_what_changed(restore):
    """A restart used to compare its first trigger against nothing and re-send every group,
    rows the sink had already committed. The last emission is recomputed from the restored
    fold instead, through both ways recovery restores one (a snapshot, or a snapshot and
    its deltas)."""
    from batcher.core.streaming_query import AggregateProcessor

    ds = bt.from_pydict({"k": ["a", "b"], "v": [1.0, 2.0]})
    plan = ds.group_by("k").agg(s=bt.col("v").sum())._plan
    epoch = lambda keys, values: pa.record_batch({"k": keys, "v": values}, schema=_SCHEMA)  # noqa: E731

    before = AggregateProcessor(plan, update_only=True)
    before.process(epoch(["a", "b"], [1.0, 2.0]))
    restarted = AggregateProcessor(plan, update_only=True)
    state = before.snapshot_state()
    if restore == "snapshot":
        restarted.restore_state(state)
    else:
        restarted.restore_state_chain([state])
    (emitted,) = restarted.process(epoch(["a"], [1.0]))
    assert emitted.column("k").to_pylist() == ["a"]
    # The control: without a restart, the same epoch sends the same one group.
    (changed,) = before.process(epoch(["a"], [1.0]))
    assert changed.column("k").to_pylist() == ["a"]


def test_an_unchanged_result_after_a_restart_sends_nothing():
    from batcher.core.streaming_query import AggregateProcessor

    plan = bt.from_pydict({"k": ["a"], "v": [1.0]}).group_by("k").agg(s=bt.col("v").sum())._plan
    before = AggregateProcessor(plan, update_only=True)
    before.process(pa.record_batch({"k": ["a"], "v": [1.0]}, schema=_SCHEMA))
    restarted = AggregateProcessor(plan, update_only=True)
    restarted.restore_state(before.snapshot_state())
    empty = pa.record_batch({"k": pa.array([], pa.string()), "v": pa.array([], pa.float64())})
    assert restarted.process(empty) == []


@pytest.mark.parametrize("update_only", [True, False])
def test_a_restarted_keyless_aggregate_does_not_flush_its_empty_input_row(update_only):
    """A global aggregate owes the one `0`/NULL row only to a stream that never produced a
    result. Restored from a run that did, and stopped with no new rows, it flushed that row
    anyway, which an upsert sink takes as the latest value of the one row it holds."""
    from batcher.core.streaming_query import AggregateProcessor

    plan = bt.from_pydict({"k": ["a"], "v": [1.0]}).agg(s=bt.col("v").sum())._plan
    before = AggregateProcessor(plan, update_only=update_only)
    before.process(pa.record_batch({"k": ["a"], "v": [4.0]}, schema=_SCHEMA))
    restarted = AggregateProcessor(plan, update_only=update_only)
    restarted.restore_state(before.snapshot_state())
    assert restarted.finalize() == []
    # The control: a stream that never produced a result is still owed the row.
    assert len(AggregateProcessor(plan, update_only=update_only).finalize()) == 1
