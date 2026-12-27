"""CPU and memory of this process over the last half hour, for the System page's charts.

Sampled only while a dashboard is running. One reading is two cheap `psutil` calls.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from batcher._internal.hardware import available_cpu_count, machine_memory_bytes
from batcher._internal.logging import note_suppressed

__all__ = ["ResourceHistory"]

_INTERVAL_S = 2.0
_MAX_SAMPLES = 900


class ResourceHistory:
    """A bounded series of readings, taken by a daemon thread between `start` and `stop`."""

    def __init__(self) -> None:
        self._samples: deque[dict[str, float]] = deque(maxlen=_MAX_SAMPLES)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: tuple[float, float] | None = None

    def start(self) -> None:
        """Begin sampling. Does nothing when `psutil` is missing or sampling already runs."""
        if self._thread is not None or not self.sample():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._work, name="batcher-ui-usage", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling. The readings taken so far are kept."""
        thread, self._thread = self._thread, None
        if thread is not None:
            self._stop.set()
            thread.join(timeout=2.0)

    def _work(self) -> None:
        while not self._stop.wait(_INTERVAL_S):
            if not self.sample():
                return

    def sample(self) -> bool:
        """Take one reading. Returns whether this machine can be read at all."""
        try:
            import psutil

            process = psutil.Process()
            times, memory = process.cpu_times(), process.memory_info().rss
        except Exception as exc:  # psutil is optional, and a container may refuse the read
            note_suppressed("observe", "read this process's CPU and memory", exc)
            return False
        now, used = time.monotonic(), times.user + times.system
        if self._last is not None:
            wall = now - self._last[0]
            busy = (used - self._last[1]) / wall if wall > 0 else 0.0
            self._samples.append({"wall": time.time(), "cores": max(busy, 0.0), "memory": memory})
        self._last = (now, used)
        return True

    def snapshot(self) -> dict[str, Any]:
        """The readings, oldest first, and the limits to draw them against."""
        return {
            "samples": list(self._samples),
            "cores": available_cpu_count(),
            "memory": machine_memory_bytes() or None,
        }
