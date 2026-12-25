"""The sample pass of a distributed sort reads the key, not the rows.

A cold range sort runs its map prefix twice: once to sample the leading key, once to
partition. The first pass returns a few dozen floats per partition and was reading every
column the sort carries to produce them.
"""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from batcher.dist.sort_boundaries import key_sample_stage
from batcher.plan.expr_ir import Col, Lit
from batcher.plan.logical import Filter, Project, Projection, Scan
from batcher.plan.schema import SchemaRef

pytestmark = pytest.mark.unit

_SCHEMA = SchemaRef.from_arrow(
    pa.schema([("k", pa.int64()), ("flag", pa.int64()), ("payload", pa.string())])
)
_WIDE = [["k"], "flag", "payload"]


def _split_part(name: str) -> dict:
    return {"splits": [name], "projection": _WIDE, "predicate": None, "version": f"v-{name}"}


def test_only_the_key_is_read():
    parts = [_split_part("a"), _split_part("b")]
    _ir, sampled = key_sample_stage(Scan(0, _SCHEMA), ["k"], parts)

    assert [p["projection"] for p in sampled] == [["k"], ["k"]]
    # The same rows of the same files: only the columns changed.
    assert [(p["splits"], p["version"]) for p in sampled] == [(["a"], "v-a"), (["b"], "v-b")]
    assert parts[0]["projection"] == _WIDE, "the map stage's own descriptors were changed"


def test_a_filters_column_is_still_read_and_still_filters():
    """The sample must describe the rows the sort partitions, which are the filtered ones."""
    plan = Filter(Scan(0, _SCHEMA), Col("flag") > Lit(3))
    ir, sampled = key_sample_stage(plan, ["k"], [_split_part("a")])

    assert sorted(sampled[0]["projection"]) == ["flag", "k"]
    assert '"op": "filter"' in json.dumps(json.loads(ir))


def test_a_renamed_or_computed_key_reads_what_it_is_made_of():
    plan = Project(
        Scan(0, _SCHEMA),
        (
            Projection(alias="total", expr=Col("k") + Col("flag")),
            Projection(alias="payload", expr=Col("payload")),
        ),
    )
    _ir, sampled = key_sample_stage(plan, ["total"], [_split_part("a")])
    assert sorted(sampled[0]["projection"]) == ["flag", "k"]


def test_an_in_memory_partition_is_left_alone():
    part = {"batches": [pa.record_batch({"k": [1], "flag": [2], "payload": ["x"]})]}
    _ir, sampled = key_sample_stage(Scan(0, _SCHEMA), ["k"], [part])
    assert sampled[0] is part
