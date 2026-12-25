"""What a shuffle stage cost a Flight worker, over and above its metered sub-plans.

Most of a distributed stage's work is not a sub-plan. Decoding the input, hashing rows into
buckets, encoding and serving them, fetching and merging the other side: none of it produces an
`ExecMetrics` document, so the driver added up the documents and reported a small fraction of
the CPU the cluster had burned. A 200M-row aggregate that used about 700 CPU-seconds reported
46 ms (`benchmarks/cluster/cpu_metrics_fidelity.py`).

A worker is one process, and the operating system already counts all of it. The engine knows
which part of that its metered executions report, so what is left is the rest of the stage
(`bc_interp::unmetered_cpu_ns`). This reads it from a query's first call on the worker until the
driver drains the stage, and ships it as one more document with no operators in it. The
documents then add up to the process's own figure.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator

from batcher._internal.native import engine

__all__ = ["StageCpu", "driver_cost", "stage_cpu"]


def _unmetered_cpu_ns() -> int:
    """The engine's count, or 0 from a worker still holding an engine that predates it."""
    count = getattr(engine(), "unmetered_cpu_ns", None)
    return count() if count is not None else 0


class StageCpu:
    """The unmetered CPU this process spent on each query it is serving, between drains.

    A fleet serves several queries at once and the clock counts the process, so CPU burned
    while `n` queries have work here is split evenly between them. That is the engine's own
    convention for overlapping executions (`bc_interp::ActiveExecution`): no one query's part
    is a measurement, but they add up to what was used.
    """

    #: Queries tracked at once. One that never drains is ended by `clear_plan`; this bounds
    #: what a driver that died in between can leave behind. As many ended ones are remembered.
    _OPEN_KEPT = 64

    def __init__(
        self,
        cpu_clock: Callable[[], int] = _unmetered_cpu_ns,
        wall_clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._cpu_clock = cpu_clock
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        # Plan id -> (share and wall clock when it opened, whether another query overlapped it).
        self._open: dict[int, tuple[float, int, bool]] = {}
        self._ended: deque[int] = deque(maxlen=self._OPEN_KEPT)
        self._share = 0.0
        self._seen = 0  # only read once a query is open, and opening one brings it up to date

    def _advance(self) -> None:
        now = self._cpu_clock()
        if self._open:
            self._share += (now - self._seen) / len(self._open)
        self._seen = now

    def open(self, plan: int) -> None:
        """Start counting for `plan`, unless it is already counted or its query is over.

        A call left over from a finished query can still start. Counting for it would take a
        share of every later query's CPU, with no drain left to end it.

        Args:
            plan: The shuffle plan id the call carries.
        """
        with self._lock:
            if plan in self._open or plan in self._ended:
                return
            self._advance()
            if len(self._open) >= self._OPEN_KEPT:
                del self._open[next(iter(self._open))]
            others = bool(self._open)
            if others:
                self._open = {p: (cpu, wall, True) for p, (cpu, wall, _) in self._open.items()}
            self._open[plan] = (self._share, self._wall_clock(), others)

    def close(self, plan: int) -> tuple[int, int, bool]:
        """Stop counting for `plan`.

        Args:
            plan: The shuffle plan id.

        Returns:
            CPU and wall nanoseconds since it opened and whether another query overlapped it;
            zeros when it was not open.
        """
        with self._lock:
            self._advance()
            opened = self._open.pop(plan, None)
            if opened is None:
                return 0, 0, False
            cpu, wall, shared = opened
            return int(self._share - cpu), self._wall_clock() - wall, shared

    def end(self, plan: int) -> None:
        """Stop counting for `plan` for good: its query is over.

        Args:
            plan: The shuffle plan id, which no later query reuses.
        """
        with self._lock:
            self._ended.append(plan)
        self.close(plan)

    def unreported(self, plan: int, documents: Iterable[str]) -> str:
        """Close `plan`'s stage and return what its documents leave out, as a document.

        Args:
            plan: The shuffle plan id being drained.
            documents: The stage's `ExecMetrics` documents, whose wall clock is taken off the
                stage's. Their CPU never was in this count.

        Returns:
            An `ExecMetrics` document with no operators, or `""` when nothing was left out.
        """
        cpu, wall, shared = self.close(plan)
        for document in documents:
            try:
                wall -= int((json.loads(document).get("query") or {}).get("wall_ns") or 0)
            except (ValueError, TypeError, AttributeError):
                continue
        if cpu <= 0:
            return ""
        # Metered sub-plans can run side by side, so their wall clocks may exceed the stage's.
        query = {"cpu_ns": cpu, "wall_ns": max(0, wall), "shared": shared}
        return json.dumps({"ops": [], "query": query})


_STAGE_CPU = StageCpu()


#: Keys for `driver_cost`, below zero so none is a shuffle plan's.
_driver_keys = itertools.count(-1, -1)


@contextlib.contextmanager
def driver_cost(metrics_out: list[dict]) -> Iterator[None]:
    """Append what this process itself spent inside the block, as an `ExecMetrics` document.

    For a route that does its work here outside any metered execution, such as a device plan on
    a machine that has the GPU. Metered executions are left out, as they are from a stage's.

    Args:
        metrics_out: Where the document goes.
    """
    key = next(_driver_keys)
    _STAGE_CPU.open(key)
    try:
        yield
    finally:
        document = _STAGE_CPU.unreported(key, ())
        if document:
            metrics_out.append(json.loads(document))


def stage_cpu() -> StageCpu:
    """This process's own accounting. A Flight worker is the only actor in its process."""
    return _STAGE_CPU
