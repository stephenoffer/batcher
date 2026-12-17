"""An in-memory source crosses into the engine once, not once per query (`io.source.imported`).

What must hold: the engine-side import is built on the first query and reused by later ones; a
batch list that has changed since it was read is passed as batches, never as a stale import; the
list is the same list to every other caller; a pickled read, or a pickled source's memo, comes
back as itself with an import of its own; and the answer is identical either way.
"""

from __future__ import annotations

import pickle

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.io import InMemorySource
from batcher.io.source.imported import ImportedBatches, engine_sources

pytestmark = pytest.mark.unit


def _table(rows: int = 50_000) -> pa.Table:
    batches = [
        pa.record_batch(
            {"k": [i % 7 for i in range(lo, lo + 5_000)], "v": list(range(lo, lo + 5_000))}
        )
        for lo in range(0, rows, 5_000)
    ]
    return pa.Table.from_batches(batches)


@pytest.fixture
def imports(monkeypatch):
    """Count the engine-side imports the executor asks for."""
    real = engine().ImportedRelation
    made: list[int] = []

    def counting(batches):
        made.append(len(batches))
        return real(batches)

    monkeypatch.setattr(engine(), "ImportedRelation", counting, raising=False)
    return made


def test_a_source_is_imported_once_across_queries(imports):
    ds = bt.from_arrow(_table())
    query = ds.group_by("k").agg(s=bt.col("v").sum()).sort("k")
    first = query.to_pydict()
    again = query.to_pydict()
    assert first == again
    assert imports == [10], "the second query re-imported its source"


def test_the_answer_is_the_same_with_and_without_the_import(monkeypatch):
    table = _table()
    want = bt.from_arrow(table).group_by("k").agg(s=bt.col("v").sum()).sort("k").to_pydict()
    monkeypatch.setattr(ImportedBatches, "engine_relation", lambda self: None)
    got = bt.from_arrow(table).group_by("k").agg(s=bt.col("v").sum()).sort("k").to_pydict()
    assert got == want


def test_a_changed_list_is_passed_as_its_batches(imports):
    src = InMemorySource(_table().to_batches())
    read = src.read(["v"])
    assert engine_sources([read])[0] is not read, "an unchanged read is passed as its import"
    changed = src.read(["v"])
    changed.append(changed[0])
    assert engine_sources([changed])[0] is changed
    reordered = src.read(["v"])
    reordered.reverse()
    assert engine_sources([reordered])[0] is reordered


def test_every_read_of_a_projection_shares_one_import(imports):
    src = InMemorySource(_table().to_batches())
    one, two = src.read(["v"]), src.read(["v"])
    assert one is not two, "each caller gets a list it may change"
    assert engine_sources([one])[0] is engine_sources([two])[0]
    assert imports == [10]


def test_it_pickles_as_itself_with_an_import_of_its_own(imports):
    src = InMemorySource(_table().to_batches())
    read = src.read(["v"])
    engine_sources([read])
    back = pickle.loads(pickle.dumps(read))
    assert type(back) is ImportedBatches
    assert [b.num_rows for b in back] == [b.num_rows for b in read]
    assert engine_sources([back])[0] is not engine_sources([read])[0]
    assert imports == [10, 10]


def test_a_source_pickled_after_a_read_still_reads():
    # How a source reaches a Ray worker: with the memo its reads filled, which a worker then
    # reads from. A memo that unpickled as plain lists raised there on every read.
    src = InMemorySource(_table().to_batches())
    want = pa.Table.from_batches(src.read(["v"]))
    back = pickle.loads(pickle.dumps(src))
    assert pa.Table.from_batches(back.read(["v"])).equals(want)


def test_a_plain_list_passes_through():
    batches = _table().to_batches()
    assert engine_sources([batches])[0] is batches


def test_a_profiled_query_uses_the_import_too(imports):
    """`explain(analyze=True)` reaches the engine through its own metered entry point."""
    ds = bt.from_arrow(_table())
    query = ds.group_by("k").agg(s=bt.col("v").sum())
    query.explain(analyze=True)
    query.explain(analyze=True)
    assert imports == [10], "the profiled path re-imported its source"


def test_a_source_bound_twice_imports_each_binding_once(imports):
    """A self-join reads each binding's own projection, imported once (`stages._shared_reads`)."""
    ds = bt.from_arrow(_table())
    totals = ds.group_by("k").agg(t=bt.col("v").sum())
    query = ds.join(totals, on="k").group_by("k").agg(n=bt.col("t").max()).sort("k")
    first = query.to_pydict()
    made = len(imports)
    assert made >= 1, "neither binding crossed as an import"
    assert query.to_pydict() == first
    assert len(imports) == made, "the second query re-imported a binding"
