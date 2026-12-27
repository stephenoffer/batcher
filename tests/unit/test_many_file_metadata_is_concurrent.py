"""Planning a remote many-file read asks for the files' sizes and footers side by side.

Text, log and ORC sources asked for them one after another, so a thousand objects cost the
driver a thousand round trips end to end. A barrier proves the overlap without timing it: each
request waits for a second one, which never comes if they are serial.
"""

from __future__ import annotations

import threading

import pyarrow as pa
import pyarrow.orc as orc
import pytest

from batcher.io import _concurrent
from batcher.io.formats.semistructured.logs import LogSource
from batcher.io.formats.structured import orc as orc_module
from batcher.io.formats.unstructured.text import TextSource

pytestmark = pytest.mark.unit


@pytest.fixture
def meet(monkeypatch):
    """Files count as remote, and `meet()` returns only once two threads are inside it."""
    monkeypatch.setattr(_concurrent, "is_local_path", lambda _path: False)
    return threading.Barrier(2, timeout=5).wait


class _Meeting:
    """The real filesystem, whose size requests have to overlap."""

    def __init__(self, fs, meet) -> None:
        self._fs, self._meet = fs, meet

    def __getattr__(self, name):
        return getattr(self._fs, name)

    def size(self, path):
        self._meet()
        return self._fs.size(path)


@pytest.mark.parametrize(("source_type", "column"), [(TextSource, "text"), (LogSource, "line")])
def test_line_sources_size_files_side_by_side(tmp_path, meet, source_type, column):
    for i in range(4):
        (tmp_path / f"f{i}.txt").write_text(f"{i}\n" * 50)
    source = source_type(str(tmp_path / "*.txt"))
    source._fs = _Meeting(source._fs, meet)
    splits = source.splits(target_size=40, projection=[column])
    assert len(splits) > 4  # ranged, so the sizes were read
    rows = [v for s in splits for b in s.read() for v in b.to_pydict()[column]]
    assert sorted(rows) == sorted(str(i) for i in range(4) for _ in range(50))


def test_orc_reads_footers_side_by_side(tmp_path, monkeypatch, meet):
    for i in range(4):
        orc.write_table(pa.table({"a": [i, i]}), str(tmp_path / f"f{i}.orc"))
    real = orc_module._orc_footer

    def footer(path):
        meet()
        return real(path)

    monkeypatch.setattr(orc_module, "_orc_footer", footer)
    stats = orc_module.ORCSource(str(tmp_path)).statistics()
    assert (stats.row_count, stats.row_group_count) == (8, 4)
    assert stats.byte_size == sum(p.stat().st_size for p in tmp_path.iterdir())
