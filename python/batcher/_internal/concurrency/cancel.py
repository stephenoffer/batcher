"""Asks the executor to stop a query, from a layer that may not import it.

`observe` serves the dashboard's Cancel button and is neutral: it cannot import `core`, which is
where cancellation lives. So `core` provides its function here when it loads, and whoever holds a
query's cancel id can call it without knowing who answers.
"""

from __future__ import annotations

from collections.abc import Callable

__all__ = ["provide_cancel", "request_cancel"]

_cancel: Callable[[str], bool] | None = None


def provide_cancel(cancel: Callable[[str], bool]) -> None:
    """Install the function that stops a query, given its cancel id."""
    global _cancel
    _cancel = cancel


def request_cancel(cancel_id: str) -> bool:
    """Ask a running query to stop.

    Args:
        cancel_id: The id carried by the query's `QUERY_START` event.

    Returns:
        Whether a query with that id was running. False too when nothing can cancel.
    """
    return bool(_cancel and cancel_id and _cancel(cancel_id))
