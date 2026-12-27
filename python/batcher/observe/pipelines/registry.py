"""Durable per-pipeline notes — the one thing about a pipeline that outlives the process.

Everything else the dashboard shows is a *measurement*: it belongs to a run and is
recomputed from the event stream. A pipeline's **name** is different. It is a fact about
the pipeline as a thing you return to — "nightly rollup", "the report that keeps spilling"
— and it has to survive a restart, or naming it was pointless.

So this is the dashboard's one piece of writable, persistent state. It maps a pipeline id
(the plan signature Kyber already keys learned stats on) to a small record: a human name, a
free-text note, tags, whether it is starred, which warnings were muted for it, and when it was
first seen. It also remembers what the pipeline was called and how it last went, so a pipeline
whose runs have all aged out can still be found and recognized.

It is a JSON file under `$BATCHER_HOME`, written atomically. It is not an archive of runs: a
pipeline is one small record however often it runs.

Several processes may share the file. A write therefore re-reads it and changes only the fields
this process set, so one dashboard never undoes a name given in another.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from batcher._internal.logging import get_logger
from batcher._internal.paths import batcher_home

__all__ = ["PipelineMeta", "PipelineRegistry"]

#: The longest a name or note may be. A generous ceiling that still stops the file from
#: growing without bound if the write endpoint is ever handed something pathological.
_MAX_NAME = 200
_MAX_NOTE = 2000
_MAX_TAGS = 20
_MAX_TAG = 40
#: Past this many pipelines, the ones nobody named, tagged or starred are dropped, longest
#: unseen first. A program that builds a new plan shape per query would otherwise grow the file
#: without end.
_MAX_ENTRIES = 20_000


@dataclass(slots=True)
class PipelineMeta:
    """The durable facts about one pipeline: what people said about it, and how it last went."""

    name: str = ""
    note: str = ""
    first_seen_wall: float = 0.0
    tags: tuple[str, ...] = ()
    starred: bool = False
    #: Rules whose warnings are muted for this pipeline.
    muted: tuple[str, ...] = ()
    #: The name generated from its plan, and its last finished run.
    title: str = ""
    about: str = ""
    last_wall: float = 0.0
    last_status: str = ""
    last_ms: float = 0.0

    @property
    def kept(self) -> bool:
        """Whether a person has said anything about this pipeline."""
        return bool(self.name or self.note or self.tags or self.starred or self.muted)

    def to_dict(self) -> dict[str, Any]:
        """The record as JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> PipelineMeta:
        """Read a stored record, tolerating one written by another version."""
        return cls(
            name=str(record.get("name") or "")[:_MAX_NAME],
            note=str(record.get("note") or "")[:_MAX_NOTE],
            first_seen_wall=_number(record.get("first_seen_wall")),
            tags=_words(record.get("tags")),
            starred=bool(record.get("starred")),
            muted=_words(record.get("muted")),
            title=str(record.get("title") or ""),
            about=str(record.get("about") or ""),
            last_wall=_number(record.get("last_wall")),
            last_status=str(record.get("last_status") or ""),
            last_ms=_number(record.get("last_ms")),
        )


def _number(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _words(value: Any) -> tuple[str, ...]:
    """A list of short labels, trimmed, without blanks or repeats."""
    if not isinstance(value, (list, tuple)):
        return ()
    words = (" ".join(str(v).split())[:_MAX_TAG] for v in value)
    return tuple(dict.fromkeys(w for w in words if w))[:_MAX_TAGS]


class PipelineRegistry:
    """A JSON-backed map from pipeline id to its durable metadata.

    Reads are served from an in-memory copy. What a person sets is written at once; what the
    dashboard notices by itself is written by `flush`, which its background thread calls, so a
    busy engine does not rewrite the file for every run.

    Construct with an explicit `path` in a test; the default resolves under `$BATCHER_HOME`.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._path = path if path is not None else batcher_home() / "pipelines.json"
        #: The fields set here and not yet written, per pipeline.
        self._dirty: dict[str, set[str]] = {}
        self._unwritable = False
        self._entries = self._read()
        #: Goes up on every change, so a cached listing can tell when it is stale.
        self.revision = 0

    # --- persistence --------------------------------------------------------

    def _read(self) -> dict[str, PipelineMeta]:
        """The file's records, tolerating its absence or corruption.

        A registry that raised on a malformed file would take the whole dashboard down for a
        stray edit to a convenience file. A bad file is logged and treated as empty; the
        next write replaces it with something valid.
        """
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            get_logger("observe").warning(
                "pipeline registry at %s is unreadable; starting empty", self._path
            )
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): PipelineMeta.from_dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def flush(self) -> None:
        """Write what has changed since the last write. A no-op when nothing has."""
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        """Fold this process's changes into the file, atomically. Assumes `_lock` is held.

        Atomic via write-to-temp-then-rename, so a crash mid-write can never leave a
        truncated file that `_read` would then discard — the previous good file stays until
        the new one is complete. A failure to write is logged, not raised: losing a rename
        must not fail a query or a dashboard poll.
        """
        if not self._dirty:
            return
        merged = {**self._entries, **self._read()}
        for key, fields in self._dirty.items():
            mine = self._entries[key]
            merged[key] = replace(merged[key], **{f: getattr(mine, f) for f in fields})
        self._entries = merged
        self._trim()
        payload = json.dumps({k: v.to_dict() for k, v in self._entries.items()}, indent=1)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(payload)
            os.replace(tmp, self._path)
        except OSError:
            # Kept as unwritten, so it is tried again; said once, because that is every flush.
            if not self._unwritable:
                get_logger("observe").warning(
                    "could not persist the pipeline registry to %s", self._path, exc_info=True
                )
            self._unwritable = True
        else:
            self._unwritable = False
            self._dirty.clear()
        self.revision += 1

    def _trim(self) -> None:
        extra = len(self._entries) - _MAX_ENTRIES
        if extra <= 0:
            return
        idle = sorted(
            (k for k, v in self._entries.items() if not v.kept),
            key=lambda k: max(self._entries[k].last_wall, self._entries[k].first_seen_wall),
        )
        for key in idle[:extra]:
            del self._entries[key]
            self._dirty.pop(key, None)

    def _change(self, pipeline_id: str, **fields: Any) -> None:
        """Set fields on an entry and note them as unwritten. Assumes `_lock` is held."""
        entry = self._entries.get(pipeline_id) or PipelineMeta()
        self._entries[pipeline_id] = replace(entry, **fields)
        self._dirty.setdefault(pipeline_id, set()).update(fields)
        self.revision += 1

    # --- read ---------------------------------------------------------------

    def get(self, pipeline_id: str) -> PipelineMeta | None:
        """The stored metadata for a pipeline, or `None` if it has none."""
        with self._lock:
            return self._entries.get(pipeline_id)

    def all(self) -> dict[str, PipelineMeta]:
        """A copy of the whole map, for merging names into a pipeline listing in one pass."""
        with self._lock:
            return dict(self._entries)

    # --- write --------------------------------------------------------------

    def seen(self, pipeline_id: str, wall: float) -> None:
        """Record that a pipeline exists, stamping its first-seen time once, and persist it.

        Called as pipelines are listed, so a pipeline a person later names already has a
        creation time attached rather than acquiring one only when renamed. Writes nothing
        and re-serializes nothing when the id is already known — the common case on every
        poll must be a dict lookup, not a file write.
        """
        self.seen_all({pipeline_id: wall})

    def seen_all(self, first_walls: dict[str, float]) -> None:
        """`seen` for many pipelines, with one write for all of them.

        Args:
            first_walls: When each pipeline id was first seen.
        """
        with self._lock:
            for pipeline_id, wall in first_walls.items():
                self._stamp(pipeline_id, wall)
            self._flush()

    def _stamp(self, pipeline_id: str, wall: float) -> None:
        """Date an entry that has no first-seen time. Assumes `_lock` is held."""
        entry = self._entries.get(pipeline_id)
        # Also reached by a pipeline named before it was ever listed; backfill the time rather
        # than leave it at zero forever.
        if pipeline_id and (entry is None or entry.first_seen_wall <= 0):
            self._change(pipeline_id, first_seen_wall=wall)

    def remember(
        self, pipeline_id: str, *, title: str, about: str, status: str, started: float, ms: float
    ) -> None:
        """Note how a pipeline's newest finished run went. Written by the next `flush`.

        Args:
            pipeline_id: The pipeline's stable id.
            title: The name generated from its plan. Empty keeps the one already known.
            about: The phrase that goes with the title.
            status: How the run ended.
            started: When it started. An older run than the one remembered changes nothing.
            ms: How long it took.
        """
        with self._lock:
            self._stamp(pipeline_id, started)
            entry = self._entries.get(pipeline_id)
            if entry is None or started <= entry.last_wall:
                return
            named = {"title": title, "about": about} if title else {}
            last = {"last_wall": started, "last_status": status, "last_ms": ms}
            self._change(pipeline_id, **named, **last)

    def set_meta(
        self,
        pipeline_id: str,
        *,
        name: str | None = None,
        note: str | None = None,
        tags: list[str] | None = None,
        starred: bool | None = None,
        muted: list[str] | None = None,
    ) -> PipelineMeta:
        """Set what a person said about a pipeline, persisting immediately.

        Only the fields that are not `None` change, so setting a note leaves a name intact
        and vice versa. All are clamped to a sane length. Returns the resulting record.

        Args:
            pipeline_id: The pipeline's stable id (its plan signature).
            name: The new human name, or None to leave it unchanged. `""` clears it.
            note: The new free-text note, or None to leave it unchanged.
            tags: The new tags, replacing the old ones, or None to leave them unchanged.
            starred: Whether it is starred, or None to leave that unchanged.
            muted: The rules muted for it, replacing the old ones, or None.

        Returns:
            The updated `PipelineMeta`.
        """
        with self._lock:
            changes: dict[str, Any] = {}
            if name is not None:
                changes["name"] = name.strip()[:_MAX_NAME]
            if note is not None:
                changes["note"] = note.strip()[:_MAX_NOTE]
            if tags is not None:
                changes["tags"] = _words(tags)
            if starred is not None:
                changes["starred"] = starred
            if muted is not None:
                changes["muted"] = _words(muted)
            self._change(pipeline_id, **changes)
            self._flush()
            return self._entries[pipeline_id]
