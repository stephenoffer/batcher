"""Collecting what a pipeline drew, and folding the measurement back into what is learned.

The conductor's half of the energy loop: Core measures each stage, this scope collects
them, and a *measured* stage is folded into the hub on the way out so the next plan is
ranked against what this fleet actually does rather than against a datasheet.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from batcher.plan.energy import EnergyLedger, StageEnergy

__all__ = ["measure_energy"]

#: The stage records the enclosing `measure_energy` blocks must not learn from, by identity:
#: those an inner block already learned and those of an inner block that raised. A scope folds
#: its stages into the enclosing one on the way out (`energy_scope`), so without this the outer
#: block learned each inner stage a second time, and learned a failed one the inner had skipped.
_SETTLED: contextvars.ContextVar[set[int] | None] = contextvars.ContextVar(
    "batcher_energy_settled", default=None
)


@contextlib.contextmanager
def measure_energy() -> Iterator[EnergyLedger]:
    """Collect the energy every accelerator stage inside the block drew.

    A GPU-hour is what a fleet is billed; joules are what it buys. This is how a pipeline
    reports the second: each accelerator stage that runs inside the block records what it
    drew, measured from device readings where NVML is available and modelled from the device
    table where it is not, and the ledger tells the two apart.

    The ledger is filled as the block runs, so read it after the block. Render it with
    :func:`batcher.observe.format_energy_report`, or take the ratios off it directly.
    Recording is skipped entirely when `accelerator.energy.accounting` is off.

    When the block completes, every *measured* stage is folded into the learned statistics, so
    the next run's device choice is made against what this fleet delivers rather than against
    a datasheet ratio. Modelled stages are not: learning from them would teach the optimizer
    its own assumptions back. Nor is a block that raises, whose stages drew joules for work it
    did not finish; its ledger still holds what they drew. A block nested inside another
    counts its stages toward the outer block's total, and each stage is learned once, never
    from a block that raised, even when an outer block catches the error and completes.

    Returns:
        A context manager yielding the `EnergyLedger` the block's stages record into.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> with bt.measure_energy() as energy:
            ...     _ = bt.from_pydict({"x": [1, 2, 3]}).to_pydict()
            >>> energy.total_joules >= 0.0
            True
    """
    from batcher.core.energy import energy_scope

    settled = _SETTLED.get()
    token = None
    if settled is None:  # the outermost block owns the set every nested block shares
        settled = set()
        token = _SETTLED.set(settled)
    try:
        with energy_scope() as ledger:
            try:
                yield ledger
            except BaseException:
                # Learned from a block that completed only: one that raised or was cancelled
                # drew joules for work that was never finished, and folding its partial rows
                # taught an efficiency no run achieved. Its stages stay in the ledger the
                # caller holds, and in an enclosing block's total, but are never learned.
                settled.update(id(s) for s in ledger.stages)
                raise
            _learn_from([s for s in ledger.stages if id(s) not in settled])
            settled.update(id(s) for s in ledger.stages)
    finally:
        if token is not None:
            _SETTLED.reset(token)


def _learn_from(stages: list[StageEnergy]) -> None:
    """Fold a completed run's measured efficiency into the learned statistics.

    The conductor's half of the loop the architecture describes: Core measured what each stage
    drew, and this is where that measurement reaches Kyber, so the next run's device choice is
    made against what this fleet actually delivers rather than against a datasheet ratio.
    Only *measured* records are folded — a modelled figure is the datasheet restated, and
    learning from it would teach the optimizer its own assumptions.

    Best-effort: a missing hub, an unreadable backend, or a failed write is skipped rather
    than raised, because a learning path must never fail a query.
    """
    if not stages:
        return
    try:
        from batcher.core.runtime import default_hub
        from batcher.kyber.gpu import record_measured_efficiency

        hub = default_hub()
        for stage in stages:
            if not stage.measured or not stage.accelerator_type:
                continue
            if stage.tokens > 0:
                record_measured_efficiency(
                    hub, stage.accelerator_type, stage.joules, stage.tokens, kind="tokens"
                )
            elif stage.rows > 0:
                record_measured_efficiency(
                    hub, stage.accelerator_type, stage.joules, stage.rows, kind="rows"
                )
    except Exception as exc:  # learning must never break a query
        from batcher._internal.logging import note_suppressed

        note_suppressed("api", "record measured efficiency", exc)
