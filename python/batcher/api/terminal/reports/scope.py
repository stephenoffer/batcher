"""The report an operation has open, so the queries it runs join it instead of reporting too."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

from batcher.plan.profile import ProfileCollector

__all__ = ["enclosing_report", "in_report_scope", "report_scope"]

#: The id and collector of the report a write has open, which its own queries join.
_OPEN: ContextVar[tuple[str, ProfileCollector] | None] = ContextVar(
    "batcher_open_report", default=None
)


@contextlib.contextmanager
def report_scope(query_id: str, collector: ProfileCollector) -> Iterator[None]:
    """Have every query run inside the block report into `collector`, not on its own.

    Args:
        query_id: The id the enclosing operation announced.
        collector: Its collector.
    """
    token = _OPEN.set((query_id, collector))
    try:
        yield
    finally:
        _OPEN.reset(token)


def enclosing_report() -> tuple[str, ProfileCollector] | None:
    """The id and collector of the report open here, or None outside one."""
    return _OPEN.get()


def in_report_scope() -> bool:
    """Whether an enclosing operation is reporting for the queries run here."""
    return _OPEN.get() is not None
