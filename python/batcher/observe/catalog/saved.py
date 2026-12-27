"""Runs left in the event log, by this process earlier or by any other.

Every query leaves one JSON document on disk (`api.terminal.event_log`). Reading them is what
lets a dashboard started now show last night's runs, and what lets one dashboard cover every
process that shares a `$BATCHER_HOME`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from batcher._internal.logging import note_suppressed
from batcher._internal.paths import batcher_home
from batcher.config import Config, active_config
from batcher.observe.catalog.names import name_plan
from batcher.observe.catalog.summary import ended_as

__all__ = ["SavedRuns", "event_log_dir"]

#: What a query id looks like (`event_log._query_id`). Checked before an id becomes a file name,
#: because an id also arrives from a URL.
_ID = re.compile(r"\d{8}-\d{6}-\d+-\d{6,}")


def event_log_dir(config: Config | None = None) -> Path:
    """Where the engine writes its event log under `config`, or under the active one."""
    configured = (config or active_config()).observability.event_log_dir
    return Path(configured) if configured else batcher_home() / "logs"


class SavedRuns:
    """The documents in one event-log directory, read as runs."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._seen: set[str] = set()

    def fresh(self, limit: int) -> list[str]:
        """Ids of documents not returned before, oldest first and at most `limit` of the newest.

        Args:
            limit: The most to return. Older unread documents beyond it are skipped for good,
                since they would be the first ones dropped anyway.
        """
        try:
            names = {e.name[:-5] for e in os.scandir(self.directory) if e.name.endswith(".json")}
        except OSError:  # no run has been saved yet, or the directory is out of reach
            return []
        found = sorted(n for n in names - self._seen if _ID.fullmatch(n))
        self._seen = names
        return found[-limit:]

    def document(self, query_id: str) -> dict[str, Any] | None:
        """One run's full document, or None when it is not on disk or cannot be read."""
        if not _ID.fullmatch(query_id):
            return None
        try:
            found = json.loads((self.directory / f"{query_id}.json").read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            note_suppressed("observe", "read a saved run", exc)
            return None
        return found if isinstance(found, dict) else None

    def run(self, query_id: str) -> dict[str, Any] | None:
        """One saved run in the shape `summarize` takes, or None."""
        document = self.document(query_id)
        if document is None:
            return None
        error = str(document.get("error") or "")
        duration = float(document.get("total_ms") or 0.0)
        return {
            "id": query_id,
            "signature": str(document.get("signature") or _stand_in(document)),
            "status": ended_as(error) if error else "done",
            "started": float(document.get("started_wall") or _started(query_id)),
            "duration": duration,
            "rows": int(document.get("rows") or 0),
            "error": error,
            "label": str(document.get("label") or ""),
            "profile": document,
            "saved": True,
        }


def _started(query_id: str) -> float:
    """The start time an id was minted at, for a document written before one was recorded."""
    try:
        return time.mktime(time.strptime(query_id[:15], "%Y%m%d-%H%M%S"))
    except (ValueError, OverflowError):
        return 0.0


def _stand_in(document: dict[str, Any]) -> str:
    """A pipeline id for a document written before signatures were, from what the plan does."""
    ops = [o for o in document.get("ops") or [] if isinstance(o, dict)]
    shape = [*name_plan(document.get("logical_ir"), ops), *(str(o.get("kind")) for o in ops)]
    return "~" + hashlib.blake2b("|".join(shape).encode(), digest_size=8).hexdigest()
