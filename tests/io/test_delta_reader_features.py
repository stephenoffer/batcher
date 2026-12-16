"""A Delta reader feature Batcher does not implement is refused, never read past.

Every table here is a real one in ``tmp_path``, written by delta-rs except the column-mapped
one, which delta-rs 1.6 refuses to create and is therefore written to the protocol by hand.
The failure these guard against returns the right number of rows with the wrong values in
them and raises nothing, so each test asserts a refusal *and* a control.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher._internal.errors import BackendError
from batcher.io.formats.lakehouse.delta import DeltaSource
from batcher.io.formats.lakehouse.delta._snapshot import _unreadable_reason, open_snapshot

pytestmark = pytest.mark.io

deltalake = pytest.importorskip("deltalake")


#: The name the column-mapped table's data file stores logical column ``a`` under.
_PHYSICAL = "col-5f1c3e0a-7d2b-4c39-9a64-2b8e1f0d6c17"


def _column_mapped(path) -> None:
    """A one-commit table in name mode, as a writer that supports column mapping leaves it."""
    (path / "_delta_log").mkdir(parents=True)
    pq.write_table(pa.table({_PHYSICAL: pa.array([1, 2, 3], pa.int64())}), path / "part-0.parquet")
    field = {
        "name": "a",
        "type": "long",
        "nullable": True,
        "metadata": {"delta.columnMapping.id": 1, "delta.columnMapping.physicalName": _PHYSICAL},
    }
    actions = [
        {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}},
        {
            "metaData": {
                "id": "4b2d7c1e-0f3a-4e5b-8c6d-9a1b2c3d4e5f",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps({"type": "struct", "fields": [field]}),
                "partitionColumns": [],
                "configuration": {
                    "delta.columnMapping.mode": "name",
                    "delta.columnMapping.maxColumnId": "1",
                },
                "createdTime": 0,
            }
        },
        {
            "add": {
                "path": "part-0.parquet",
                "partitionValues": {},
                "size": (path / "part-0.parquet").stat().st_size,
                "modificationTime": 0,
                "dataChange": True,
            }
        },
    ]
    log = "".join(json.dumps(action) + "\n" for action in actions)
    (path / "_delta_log" / "00000000000000000000.json").write_text(log)


def test_a_column_mapped_table_is_refused_rather_than_read_as_nulls(tmp_path) -> None:
    """Its data files name the column ``col-<uuid>``, so a by-name read is all NULL."""
    path = tmp_path / "mapped"
    _column_mapped(path)
    # The hazard, shown on the table itself: the log calls the column `a` and the data file
    # does not, so a reader matching by logical name finds nothing to read.
    assert deltalake.DeltaTable(str(path)).schema().to_arrow().names == ["a"]
    assert pq.read_schema(path / "part-0.parquet").names == [_PHYSICAL]

    path = str(path)
    with pytest.raises(BackendError, match="column mapping"):
        list(DeltaSource(path).iter_batches())
    with pytest.raises(BackendError, match="column mapping"):
        DeltaSource(path).schema()


def test_metadata_only_questions_still_answer_on_a_refused_table(tmp_path) -> None:
    """Counting files from the log reads no column, so it has nothing to get wrong."""
    path = tmp_path / "mapped"
    _column_mapped(path)
    assert open_snapshot(str(path)).add_actions().num_rows == 1


def test_an_unknown_reader_feature_is_refused_by_name() -> None:
    def table(features: list[str] | None, version: int = 3) -> SimpleNamespace:
        protocol = SimpleNamespace(min_reader_version=version, reader_features=features)
        return SimpleNamespace(
            protocol=lambda: protocol,
            metadata=lambda: SimpleNamespace(configuration={}),
        )

    assert "futureFeature" in (_unreadable_reason(table(["futureFeature"])) or "")
    assert "typeWidening" in (_unreadable_reason(table(["deletionVectors", "typeWidening"])) or "")
    assert "reader version 4" in (_unreadable_reason(table(None, version=4)) or "")
    # What delta-rs turns on for an ordinary DV-enabled table must stay readable.
    assert _unreadable_reason(table(["deletionVectors", "variantType"])) is None
    assert _unreadable_reason(table(None, version=1)) is None


def _dv_enabled(path: str) -> None:
    deltalake.write_deltalake(
        path,
        pa.table({"id": list(range(6))}),
        configuration={"delta.enableDeletionVectors": "true"},
    )


def _deletion_vectors_fail(monkeypatch) -> None:
    def boom(self):
        raise RuntimeError("deletion vector file unreadable")

    monkeypatch.setattr(deltalake.DeltaTable, "deletion_vectors", boom)


def test_unreadable_deletion_vectors_fail_closed(tmp_path, monkeypatch) -> None:
    """Reading on without the vectors would hand every deleted row back."""
    path = str(tmp_path / "dv")
    _dv_enabled(path)
    _deletion_vectors_fail(monkeypatch)

    source = DeltaSource(path)
    with pytest.raises(BackendError, match="deletion vectors"):
        list(source.iter_batches())
    with pytest.raises(BackendError, match="deletion vectors"):
        source.row_count()


def test_a_table_that_cannot_have_deletion_vectors_reads_through_the_same_failure(
    tmp_path, monkeypatch
) -> None:
    """Without the reader feature, "no vectors" is true whatever the API says."""
    path = str(tmp_path / "plain")
    deltalake.write_deltalake(path, pa.table({"id": list(range(6))}))
    _deletion_vectors_fail(monkeypatch)

    out = pa.Table.from_batches(list(DeltaSource(path).iter_batches()))
    assert sorted(out.column("id").to_pylist()) == list(range(6))


def test_a_dv_enabled_table_with_readable_vectors_still_reads(tmp_path) -> None:
    path = str(tmp_path / "dv")
    _dv_enabled(path)
    assert "deletionVectors" in (deltalake.DeltaTable(path).protocol().reader_features or [])

    out = pa.Table.from_batches(list(DeltaSource(path).iter_batches()))
    assert sorted(out.column("id").to_pylist()) == list(range(6))
