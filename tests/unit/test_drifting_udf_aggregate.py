"""Partitions of one map stage that infer different types still aggregate to one answer.

A pandas function over an integer column returns floats from a partition holding a null, and an
untyped column from one holding nothing else. Single-node reconciles those before aggregating;
the distributed fold combined the partial states as they came and failed.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher._internal.native import engine
from batcher.dist.reduction.drift import DriftingFold, partial_of_mapped
from batcher.io.schema.evolution import reconcile_batches
from batcher.plan.ir_specs import agg_spec_json

pytestmark = pytest.mark.unit

_INT, _FLOAT, _NULL = pa.int64(), pa.float64(), pa.null()

#: One `(keys, values)` batch per partition, typed as a function would have inferred them.
_STAGES = {
    "int-then-float": [("ab", [1, 2], _INT), ("ab", [3.0, None], _FLOAT)],
    "float-then-int": [("ab", [3.0, None], _FLOAT), ("ab", [1, 2], _INT)],
    "all-null-value": [("ab", [None, None], _NULL), ("ab", [1, 2], _INT)],
    "null-int-float": [("a", [None], _NULL), ("ab", [1, 2], _INT), ("b", [0.5], _FLOAT)],
    "agree": [("ab", [1, 2], _INT), ("ba", [3, 4], _INT)],
}


def _batch(keys, values, dtype, extra=None):
    columns = {"k": pa.array(list(keys)), "v": pa.array(values, dtype)}
    if extra is not None:
        columns["unused"] = extra
    return pa.record_batch(columns)


def _spec():
    ds = bt.from_pydict({"k": ["a"], "v": [1]})
    plan = (
        ds.group_by("k")
        .agg(s=col("v").sum(), lo=col("v").min(), n=col("v").count(), m=col("v").mean())
        ._plan
    )
    return agg_spec_json(plan)


def _run(parts):
    """Fold `parts` as the driver does; return the finished rows and which were run again."""
    gk, aj = _spec()
    fold = DriftingFold(gk, aj)
    for idx, part in enumerate(parts):
        fold.add(idx, partial_of_mapped([part], gk, aj))
    again: list[int] = []

    def rerun(indices, target):
        again.extend(indices)
        return [partial_of_mapped([parts[i]], gk, aj, target) for i in indices]

    state = fold.finish(rerun)
    done = engine().combine_finalize(gk, aj, [state])
    return sorted(done.to_pylist(), key=lambda r: r["k"]), again


@pytest.mark.parametrize("name", list(_STAGES))
def test_the_answer_is_the_reconciled_one(name):
    parts = [_batch(*p) for p in _STAGES[name]]
    gk, aj = _spec()
    whole = engine().partial_aggregate(gk, aj, reconcile_batches(parts))
    want = engine().combine_finalize(gk, aj, [whole]).to_pylist()
    got, again = _run(parts)
    assert got == sorted(want, key=lambda r: r["k"])
    assert bool(again) == (name != "agree")


def test_a_column_the_aggregate_ignores_runs_nothing_again():
    parts = [
        _batch("ab", [1, 2], _INT, extra=pa.array(["x", "y"])),
        _batch("ab", [3, 4], pa.int32(), extra=pa.array([1, 2])),
    ]
    got, again = _run(parts)
    assert again == []
    assert [r["s"] for r in got] == [4, 6]


def test_empty_partitions_fold_to_nothing():
    gk, aj = _spec()
    fold = DriftingFold(gk, aj)
    fold.add(0, partial_of_mapped([], gk, aj))
    fold.add(1, partial_of_mapped([_batch("", [], _INT)], gk, aj))
    assert fold.finish(lambda *_a: pytest.fail("nothing to run again")) is None
