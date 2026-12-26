"""The aligned executor names a table by its collision-safe key, never by its shape.

An in-memory source's `identity()` is its schema and row count (`mem:{schema}:{rows}`), which
two different relations share. The aligned planner used it as "which table is this" in two
places, and both handed one relation's rows to a reader of the other:

* `analysis.cut_signature`, which lets `run.run_plan` compute a repeated cut once, read two
  joins to different lookups of one shape as one computation;
* `route.table_identity`, which `rewrite.shared_semi_scan` groups joins by, read two semi joins to
  different lookups as one, and computed both from the first lookup.

Each is paired with its control: the *same* lookup object read twice is still one table.
Pure plan analysis, so nothing here executes.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.dist.executors.aligned import route
from batcher.dist.executors.aligned.analysis import AlignedCut, KeyClass, cut_signature
from batcher.dist.executors.aligned.rewrite import shared_semi_scan
from batcher.io.source import InMemorySource
from batcher.plan.logical import Join, JoinOutputCol, Scan, Union
from batcher.plan.schema import SchemaRef

pytestmark = pytest.mark.unit

_FACTS = pa.table({"k": [1, 2, 3, 4], "v": [1.0, 2.0, 3.0, 4.0]})


def _lookup(keys: list[int]) -> InMemorySource:
    return InMemorySource(pa.table({"k": keys}).to_batches())


def _sources(shared_lookup: bool) -> list[InMemorySource]:
    """The facts bound twice (one table read twice), and a lookup for each read."""
    facts = InMemorySource(_FACTS.to_batches())
    first = _lookup([1, 3])
    second = first if shared_lookup else _lookup([2, 4])
    assert first.identity() == second.identity()  # one shape either way: the collision
    return [facts, first, facts, second]


def _semi(sources: list, fact: int, lookup: int) -> Join:
    return Join(
        left=Scan(fact, SchemaRef.from_arrow(_FACTS.schema)),
        right=Scan(lookup, SchemaRef.from_arrow(sources[lookup].schema())),
        left_keys=("k",),
        right_keys=("k",),
        join_type="semi",
        output=tuple(JoinOutputCol("left", c, c) for c in _FACTS.column_names),
    )


@pytest.mark.parametrize("shared_lookup", [False, True], ids=["two-lookups", "one-lookup"])
def test_two_semi_joins_share_one_scan_only_over_one_lookup(shared_lookup):
    sources = _sources(shared_lookup)
    plan = Union(inputs=(_semi(sources, 0, 1), _semi(sources, 2, 3)))
    found = shared_semi_scan(plan, sources, lambda sid: route.table_identity(sources[sid]))
    assert (found is not None) is shared_lookup


@pytest.mark.parametrize("shared_lookup", [False, True], ids=["two-lookups", "one-lookup"])
def test_two_cuts_are_one_computation_only_over_one_lookup(shared_lookup):
    sources = _sources(shared_lookup)
    key = KeyClass(frozenset({(0, "k"), (2, "k")}))

    def cut(fact: int, lookup: int) -> AlignedCut:
        return AlignedCut(
            _semi(sources, fact, lookup), None, key, frozenset({fact}), frozenset({lookup})
        )

    first, second = cut_signature(cut(0, 1), sources), cut_signature(cut(2, 3), sources)
    assert first is not None and second is not None
    assert (first == second) is shared_lookup
