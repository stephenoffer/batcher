"""Keeps the catalog current: runs of this process as they happen, saved ones as they appear.

A finished run is summarized off the query's own thread. The query hands over what it already
has and returns; the work is done by the next page that asks, or by the background thread,
whichever comes first.
"""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import Any

from batcher._internal.logging import note_suppressed
from batcher.observe.catalog.index import MAX_RUNS, Catalog
from batcher.observe.catalog.names import step_words
from batcher.observe.catalog.saved import SavedRuns
from batcher.observe.catalog.summary import RunSummary, summarize

__all__ = ["Feed"]

#: How often the event-log directory is checked for runs of other processes, and names are saved.
_INTERVAL_S = 3.0
_CHUNK = 200
#: Finished runs held with their full documents before the query thread summarizes them itself.
_MAX_WAITING = 200


class Feed:
    """The one writer of a `Catalog`."""

    def __init__(self, catalog: Catalog, saved: SavedRuns | None = None) -> None:
        self.catalog = catalog
        self.saved = saved
        #: True until the runs already on disk have been read.
        self.loading = saved is not None
        self._waiting: deque[dict[str, Any]] = deque()
        self._sync_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- this process -------------------------------------------------------

    def begin(self, run_id: str, signature: str, started: float, label: str, name: str) -> None:
        """Add a run that has just started.

        Args:
            run_id: The run's id.
            signature: The plan signature, or `""` for an unsigned plan.
            started: When it started, in epoch seconds.
            label: The caller's `observability.query_label`.
            name: The root operator, shown until the plan is known.
        """
        run = RunSummary(
            id=run_id,
            pipeline=signature or f"~{run_id}",
            status="running",
            started=started,
            title=step_words(name),
            label=label,
        )
        run.index()
        self.catalog.add([run])

    def finish(self, run: dict[str, Any]) -> None:
        """Take a run that has just ended, in the shape `summarize` reads."""
        self._waiting.append(run)
        if len(self._waiting) > _MAX_WAITING:
            self.sync()

    def sync(self) -> None:
        """Summarize every run handed over so far. Called before anything reads the catalog."""
        with self._sync_lock:
            done = []
            with contextlib.suppress(IndexError):
                while True:
                    done.append(self._waiting.popleft())
            if done:
                self.catalog.add(filter(None, (_summary(partial(dict, run)) for run in done)))

    # --- other processes ----------------------------------------------------

    def read_saved(self) -> None:
        """Add runs that have appeared in the event log since the last call, newest first."""
        if self.saved is None:
            return
        fresh = [i for i in self.saved.fresh(MAX_RUNS) if i not in self.catalog]
        while fresh and not self._stop.is_set():
            chunk, fresh = fresh[-_CHUNK:], fresh[:-_CHUNK]
            found = [_summary(partial(self.saved.run, run_id)) for run_id in chunk]
            self.catalog.add(filter(None, found))
        self.loading = False

    # --- background ---------------------------------------------------------

    def start(self) -> None:
        """Keep the catalog and the registry file current from a daemon thread."""
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._work, name="batcher-ui-feed", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the thread and save what it had not yet. Safe to call more than once."""
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=2.0)
        self.sync()
        self.catalog.registry.flush()

    def _work(self) -> None:
        while True:
            try:
                self.sync()
                self.read_saved()
                self.catalog.registry.flush()
            except Exception as exc:  # one bad pass must not end the updates
                note_suppressed("observe", "refresh the run catalog", exc)
            if self._stop.wait(_INTERVAL_S):
                return


def _summary(read: Callable[[], dict[str, Any] | None]) -> RunSummary | None:
    """Read and summarize one run, or None. A run that cannot be read must not stop the rest."""
    try:
        run = read()
        return summarize(run) if run else None
    except Exception as exc:  # a document from another version may not have the shape expected
        note_suppressed("observe", "summarize a run", exc)
        return None
