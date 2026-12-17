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

import functools
import os
import threading
import time
from collections.abc import Iterable
from typing import Any

from batcher._internal.logging import note_suppressed

__all__ = ["DecodeSplit"]

_HOST, _DEVICE = 0.0, 1.0
_NAMES = {_HOST: "host", _DEVICE: "device"}
_SHARES = {name: share for share, name in _NAMES.items()}
#: `BATCHER_IMAGE_DECODE_PIN` values, holding ``"auto"`` to one strategy for a measurement.
_PINS = {"host": _HOST, "device": _DEVICE}
#: The learned-parameter namespace, qualified by hardware class before use. v3 stores the
#: windows themselves rather than a folded state, so a v2 entry is never misread as one.
_LEARN_NS = "ml.image_decode_v3"
#: The newest windows a key keeps. The oldest one dropped carried 0.975**256 of a fresh
#: window's weight, about 0.2%, so the statistics are those of the full history to well under
#: the spread of a single window.
_WINDOWS_KEPT = 256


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

    Each window is saved as its own uniquely named record, and the statistics are folded from
    every saved window, oldest first, never written back as a folded state. A stage writing back
    the state it had read lost whatever another stage saved in between, on one machine or
    across a cluster, and discounting made the result depend on which write landed last. Now
    two stages finishing a window at once both count, every reader folds the windows in the
    same order, and a window saved twice counts once.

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
            arm, latency = _NAMES[self.share], seconds / rows_seen
            # Every stage's saved windows, this one's included, so another stage's observations
            # count in this choice; this stage's own alone when nothing is shared.
            shared = _record(self._key, _window(arm, latency)) if self._key else None
            self._stats = (
                shared if shared is not None else fold_observation(self._stats, arm, latency)
            )
            chosen = self._chosen()
            if chosen != self.share:
                self.share, self._skip = chosen, self._SETTLE

    def _chosen(self) -> float:
        """The placement the bandit picks from what is known, the host when nothing is."""
        from batcher.kyber.learned_tuning.bandit import ucb1_best_arm

        arm = ucb1_best_arm(self._stats, tuple(_SHARES))
        return _HOST if arm is None else _SHARES[arm]


def _window(arm: str, latency: float) -> str:
    """One window's observation, named uniquely and so that names sort oldest first.

    The wall clock rather than `perf_counter`, because windows from different machines are
    ordered against each other; a tie, or two clocks that disagree, still gives every reader
    the same order, which is what the fold needs.
    """
    return f"{time.time():017.6f}/{os.urandom(6).hex()}/{arm}/{latency!r}"


def _fold_window(stats: dict[str, Any], window: str) -> dict[str, Any]:
    """`stats` after the observation `window` names."""
    from batcher.kyber.learned_tuning.bandit import fold_observation

    _, _, arm, latency = window.split("/")
    return fold_observation(stats, arm, float(latency))


def _folded(windows: Iterable[str]) -> dict[str, Any]:
    """The bandit statistics of `windows`, folded oldest first."""
    return functools.reduce(_fold_window, sorted(windows), {})


def _recall(key: str) -> dict[str, Any]:
    """What every split on this hardware class saved under `key`, folded, or ``{}``."""
    try:
        namespace, kv = _namespace(), _cluster_kv()
        if kv is not None:
            return _folded(_kv_windows(kv, f"{namespace}/{key}/"))
        from batcher.core.runtime import default_hub

        return _folded((default_hub().get_keyed_param(namespace, key) or {}).get("windows", ()))
    except Exception as exc:  # a lost memory costs one re-measurement, never the query
        note_suppressed("ml", "recall the image decode placement", exc)
        return {}


def _record(key: str, window: str) -> dict[str, Any] | None:
    """Save `window` under `key`, returning every saved window folded; `None` if it failed.

    On a cluster a window is a key of its own, written only if absent, so concurrent stages
    never overwrite each other and the cluster store needs no compare-and-swap. Otherwise the
    window joins the key's list in one atomic update of the learned-parameter store.
    """
    try:
        namespace, kv = _namespace(), _cluster_kv()
        if kv is not None:
            prefix = f"{namespace}/{key}/"
            kv._internal_kv_put(f"{prefix}{window}".encode(), b"1", overwrite=False)
            return _folded(_kv_windows(kv, prefix))
        from batcher.core.runtime import default_hub

        _, entry = default_hub().update_keyed_param(
            namespace, key, lambda stored: _with_window(stored, window)
        )
        return _folded(entry["windows"])
    except Exception as exc:  # a lost window costs one re-measurement, never the query
        note_suppressed("ml", "save an image decode placement window", exc)
        return None


def _with_window(stored: Any, window: str) -> dict[str, list[str]]:
    """The stored window list with `window` added once, keeping the newest `_WINDOWS_KEPT`."""
    windows = list((stored or {}).get("windows", ()))
    if window in windows:
        return stored
    return {"windows": sorted([*windows, window])[-_WINDOWS_KEPT:]}


def _kv_windows(kv: Any, prefix: str) -> list[str]:
    """The newest `_WINDOWS_KEPT` windows under `prefix` in the cluster store, oldest first.

    Deletes the older ones. Every stage deletes the same ones, because every stage sorts the
    same names, so concurrent deletes agree.
    """
    names = sorted(k.decode()[len(prefix) :] for k in kv._internal_kv_list(prefix.encode()))
    for name in names[:-_WINDOWS_KEPT]:
        kv._internal_kv_del(f"{prefix}{name}".encode())
    return names[-_WINDOWS_KEPT:]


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
