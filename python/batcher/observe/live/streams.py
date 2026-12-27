"""The recent micro-batches of every continuous query, for the Streams page.

`counters.streams` holds totals for a scrape to difference. A person needs the shape over time: a
stream that falls a little further behind on every batch looks healthy in any single reading.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

from batcher._internal import events

__all__ = ["StreamHistory"]

_MAX_STREAMS = 32
_MAX_BATCHES = 240
_FIELDS = (
    "batch_id",
    "input_rows",
    "output_rows",
    "duration_ms",
    "behind_by_ms",
    "input_rows_per_second",
    "processed_rows_per_second",
    "state_rows",
    "state_bytes",
)


class StreamHistory:
    """The newest micro-batches per stream, bounded however long the streams run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._streams: dict[str, deque[dict[str, Any]]] = {}
        self._totals: dict[str, dict[str, float]] = {}

    def handle(self, event: events.Event) -> None:
        """Add one completed micro-batch from a `STREAM` event."""
        fields = event.fields
        batch = {name: fields.get(name) or 0 for name in _FIELDS}
        batch["wall"] = event.wall
        batch["phases"] = {
            key[len("duration_") : -len("_ms")]: value
            for key, value in fields.items()
            if key.startswith("duration_") and key.endswith("_ms") and key != "duration_ms"
        }
        with self._lock:
            if event.name not in self._streams and len(self._streams) >= _MAX_STREAMS:
                quiet = min(self._streams, key=lambda name: self._streams[name][-1]["wall"])
                del self._streams[quiet], self._totals[quiet]
            self._streams.setdefault(event.name, deque(maxlen=_MAX_BATCHES)).append(batch)
            total = self._totals.setdefault(event.name, {"batches": 0, "input": 0, "output": 0})
            total["batches"] += 1
            total["input"] += batch["input_rows"]
            total["output"] += batch["output_rows"]

    def __len__(self) -> int:
        return len(self._streams)

    def snapshot(self) -> list[dict[str, Any]]:
        """Every stream with its totals and newest batches (oldest first), last active first."""
        with self._lock:
            found = [
                {"name": name, **self._totals[name], "recent": list(batches)}
                for name, batches in self._streams.items()
            ]
        return sorted(found, key=lambda s: s["recent"][-1]["wall"], reverse=True)
