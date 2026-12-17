"""Where a GPU stage decodes an image column, on the host or the device, chosen on measured speed.

Layer 5 (`ml`). `device_stage` asks a `DecodeSplit` how many of a batch's JPEGs the device takes
and tells it when a batch completes; this module owns the choice and the memory of it.

Neither place is right everywhere, and the deciding facts are the workload's rather than the
part's alone. On an A10G, which has no hardware JPEG engine, a device decode runs on the SMs the
model needs: with eight cores a GPU the host decode ran 1.82x Ray Data and the device decode
1.51x, and with four cores a GPU the order flipped, 1.71x against 1.90x. A fractional split that
climbed between them lost to both (1.49x, 1.60x), because it paid the device decode's model time
and the host path's upload at once. So ``device="auto"`` chooses between the two whole
strategies, on the stage's own throughput.

A choice learned inside one stage would die with it, and a stage lives for one query: the
streamed pipeline kills its actors when the query ends. A query of a few dozen batches per GPU
cannot both measure two strategies and profit from the answer. So every observation is shared
across stages and queries, under this machine's hardware class (`metadata.hardware_scope`):
in Ray's cluster key-value store when the stage runs on a cluster, so every node of the class
learns from every other, and in the learned-parameter store otherwise. Losing it costs only a
re-measurement.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from batcher._internal.logging import note_suppressed

__all__ = ["DecodeSplit"]

_HOST, _DEVICE = 0.0, 1.0
_NAMES = {_HOST: "host", _DEVICE: "device"}
_SHARES = {name: share for share, name in _NAMES.items()}
#: `BATCHER_IMAGE_DECODE_PIN` values, holding ``"auto"`` to one strategy for a measurement.
_PINS = {"host": _HOST, "device": _DEVICE}
#: The learned-parameter namespace, qualified by hardware class before use.
_LEARN_NS = "ml.image_decode_v2"


class DecodeSplit:
    """The share of a column's JPEGs the device decodes: fixed when given, chosen when not.

    The chosen form is a two-armed bandit, Kyber's (`kyber.learned_tuning.bandit`): each window
    of completed batches is one observation of the placement it ran, as seconds a row, and the
    next placement is `ucb1_best_arm` over every observation shared under `key`. It tries the
    host, then the device, and then mostly holds the faster, going back to the other as its
    evidence ages or while the two are too close to tell apart. Completions just after a switch
    are not counted: those batches were already decoding the old way.

    A bandit rather than "hold the faster mean". One window is noisy: on four-core A10G nodes,
    single host windows read anywhere from 680 to 880 rows a second, a wider spread than the gap
    between the placements, and one run read every device window about 25% low. Simulated with
    that spread and four such early windows, a chooser holding the faster of two running means
    held the faster placement in 55% of windows and the bandit in 74%; with no biased windows,
    92% and 87%.

    Observations are folded into the latest shared state, never written back from a stage's
    own copy: that let a stale copy of one placement's statistics overwrite a fresher one.

    Args:
        share: The fixed share, or ``None`` to choose between the host and the device.
        key: The memory a chosen split reads and writes; ``None`` keeps it to itself.
    """

    # Batches an observation spans, and completions discounted after a switch (the batches
    # already in flight). A window of 8 batches against 4 in flight was mostly noise.
    _WINDOW = 24
    _SETTLE = 4

    def __init__(self, share: float | None = None, *, key: str | None = None) -> None:
        self.adaptive = share is None
        self._key = key if self.adaptive else None
        self._stats: dict[str, Any] = _recall(self._key) if self._key else {}
        self.share = self._chosen() if share is None else share
        self._times: list[float] = []
        self._rows = 0
        self._skip = self._SETTLE  # the first completions carry the cold start
        self._lock = threading.Lock()

    @classmethod
    def for_device(cls, device: str, key: str | None = None) -> DecodeSplit:
        """The split a decode's `device` asks for: all on the device, or chosen (``"auto"``).

        `BATCHER_IMAGE_DECODE_PIN` (``host`` or ``device``) holds ``"auto"`` to one strategy, so
        a measurement can time each of the two ``"auto"`` chooses between on its own.
        """
        pin = _PINS.get(os.environ.get("BATCHER_IMAGE_DECODE_PIN", ""))
        if device != "auto":
            return cls(_DEVICE)
        return cls(pin) if pin is not None else cls(key=key)

    def device_rows(self, jpegs: int) -> int:
        """How many of `jpegs` rows the device takes this batch."""
        return min(jpegs, round(self.share * jpegs))

    def observe_batch(self, rows: int, now: float | None = None) -> None:
        """Count one completed batch; at the end of a window, choose the next strategy."""
        from batcher.kyber.learned_tuning.bandit import fold_observation

        if not self.adaptive:
            return
        now = time.perf_counter() if now is None else now
        with self._lock:
            if self._skip:
                self._skip -= 1
                return
            if self._times:
                self._rows += rows  # the first completion only opens the window
            self._times.append(now)
            if len(self._times) <= self._WINDOW:
                return
            seconds, rows_seen = now - self._times[0], self._rows
            self._times, self._rows = [], 0
            if seconds <= 0 or rows_seen <= 0:
                return
            # The latest shared state, so another stage's observations count in this choice.
            latest = _recall(self._key) if self._key else self._stats
            self._stats = fold_observation(latest, _NAMES[self.share], seconds / rows_seen)
            chosen = self._chosen()
            if chosen != self.share:
                self.share, self._skip = chosen, self._SETTLE
        if self._key:
            _remember(self._key, self._stats)

    def _chosen(self) -> float:
        """The placement the bandit picks from what is known, the host when nothing is."""
        from batcher.kyber.learned_tuning.bandit import ucb1_best_arm

        arm = ucb1_best_arm(self._stats, tuple(_SHARES))
        return _HOST if arm is None else _SHARES[arm]


def _recall(key: str) -> dict[str, Any]:
    """What an earlier split on this hardware class saved under `key`, or ``{}``."""
    try:
        namespace, kv = _namespace(), _cluster_kv()
        if kv is not None:
            raw = kv._internal_kv_get(f"{namespace}/{key}".encode())
            return json.loads(raw) if raw else {}
        from batcher.core.runtime import default_hub

        return default_hub().get_keyed_param(namespace, key) or {}
    except Exception as exc:  # a lost memory costs one re-measurement, never the query
        note_suppressed("ml", "recall the image decode placement", exc)
        return {}


def _remember(key: str, state: dict[str, Any]) -> None:
    """Save a split's measurements under `key` for the next split on this hardware class."""
    try:
        namespace, kv = _namespace(), _cluster_kv()
        if kv is not None:
            kv._internal_kv_put(
                f"{namespace}/{key}".encode(), json.dumps(state).encode(), overwrite=True
            )
            return
        from batcher.core.runtime import default_hub

        default_hub().put_keyed_param(namespace, key, state)
    except Exception as exc:
        note_suppressed("ml", "remember the image decode placement", exc)


def _namespace() -> str:
    from batcher.metadata.hardware_scope import scoped

    return scoped(_LEARN_NS)


def _cluster_kv() -> Any:
    """Ray's cluster key-value store when this process belongs to a cluster, else ``None``.

    Only when Ray is already imported: a single-node stage must not pay Ray's import to learn
    that there is no cluster.
    """
    from batcher._internal.optional import loaded

    if loaded("ray") is None:
        return None
    from ray.experimental import internal_kv

    return internal_kv if internal_kv._internal_kv_initialized() else None
