"""The searchable catalog of runs and pipelines behind the dashboard.

`summary` reduces a finished run to the few facts a list needs, `findings` says what is worth
warning about, `index` holds the summaries and the pipelines they belong to, `saved` reads runs
other processes left in the event log, `feed` keeps it all current, `filters` is the search
language, and `pages` is what each dashboard page asks for.
"""

from __future__ import annotations

from batcher.observe.catalog.feed import Feed
from batcher.observe.catalog.index import Catalog
from batcher.observe.catalog.saved import SavedRuns, event_log_dir
from batcher.observe.catalog.summary import RunSummary

__all__ = ["Catalog", "Feed", "RunSummary", "SavedRuns", "event_log_dir"]
