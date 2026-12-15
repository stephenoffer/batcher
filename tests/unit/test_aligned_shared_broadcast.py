"""A held broadcast the cut body reads twice is cut down for neither join.

`aligned.hoist.hoist_broadcasts` evaluates a subtree the plan references twice (TPC-H q21's
`supplier JOIN nation` under both EXISTS arms) once, and puts one scan of its result in both
places, so one held source id is read by two joins. Two later passes assumed each held id
appears once: `reduce_broadcasts` cut the broadcast down to the rows *one* join can match,
and `sliceable_broadcasts` marked it for slicing to the key range of *one* join, after which
`run.unit_plan` slices every scan of that id. Either way the other join lost the rows only it
could match. Both now leave a broadcast read in more than one place whole.

Pure plan surgery: nothing here executes, so the scans name sources by id alone.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.dist.executors.aligned.analysis import AlignedCut, KeyClass
from batcher.dist.executors.aligned.reduce import reduce_broadcasts, sliceable_broadcasts
from batcher.plan.logical import Join, JoinOutputCol, LogicalPlan, Scan, Union
from batcher.plan.schema import SchemaRef

pytestmark = pytest.mark.unit

FACTS, OTHER, KEYS, HELD = 0, 1, 2, 3  # aligned, read whole, held reducer, held shared

_SCHEMAS = {
    FACTS: pa.schema([("k", pa.int64())]),
    OTHER: pa.schema([("k", pa.int64())]),
    KEYS: pa.schema([("k", pa.int64())]),
    HELD: pa.schema([("hk", pa.int64()), ("hx", pa.int64())]),
}


def _scan(sid: int) -> Scan:
    return Scan(sid, SchemaRef.from_arrow(_SCHEMAS[sid]))


def _join(left: int, right_key: str, held: Scan) -> Join:
    """`left.k = held.<right_key>`, emitting `k` and `hx` so two such joins can be unioned."""
    return Join(
        left=_scan(left),
        right=held,
        left_keys=("k",),
        right_keys=(right_key,),
        join_type="inner",
        output=(JoinOutputCol("left", "k", "k"), JoinOutputCol("right", "hx", "hx")),
    )


def _body(*joins: Join) -> LogicalPlan:
    return Union(inputs=joins) if len(joins) > 1 else joins[0]


def _cut(body: LogicalPlan) -> AlignedCut:
    return AlignedCut(
        body=body,
        aggregate=None,
        key=KeyClass(frozenset({(FACTS, "k")})),
        aligned=frozenset({FACTS}),
        broadcast=frozenset({OTHER, KEYS, HELD}),
    )


def _held() -> dict[int, pa.Table]:
    return {HELD: pa.table({"hk": [1, 2], "hx": [3, 4]}), KEYS: pa.table({"k": [1]})}


@pytest.mark.parametrize("shared", [False, True], ids=["read-once", "read-twice"])
def test_a_broadcast_is_sliced_to_a_units_range_only_when_read_once(shared):
    """Sliced on `hk` for the join to the facts, a second read joined on `hx` to a whole
    input loses every row whose `hk` falls outside the unit's range."""
    held = _scan(HELD)
    joins = [_join(FACTS, "hk", held)] + ([_join(OTHER, "hx", held)] if shared else [])
    body = _body(*joins)
    sliced = sliceable_broadcasts(body, _cut(body), _held())
    assert sliced == ({} if shared else {HELD: "hk"})


@pytest.mark.parametrize("shared", [False, True], ids=["read-once", "read-twice"])
def test_a_node_read_broadcast_is_cut_to_one_joins_keys_only_when_read_once(shared):
    """Joined to a held set of keys, a broadcast each node evaluates for itself is cut to
    those keys. The second join, to a whole input, needs the rows the cut removes."""
    held = _scan(HELD)
    joins = [_join(KEYS, "hk", held)] + ([_join(OTHER, "hx", held)] if shared else [])
    original = _scan(HELD)
    local: dict[int, LogicalPlan] = {HELD: original}
    tables = _held()
    del tables[HELD]  # evaluated on each node: no rows on the driver, only its plan
    reduce_broadcasts(_body(*joins), tables, local)
    assert (local[HELD] is original) is shared
