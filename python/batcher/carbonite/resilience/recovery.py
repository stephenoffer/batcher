"""Shuffle recovery — the recompute-on-failure coordination loop.

When a worker is lost mid-shuffle, the partitions it held vanish and the reducers
fetching them fail. Carbonite recovers by *recomputing* those partitions on a
surviving worker (from lineage) and retrying the fetch — bounded by a policy so a
permanently broken shuffle fails loudly instead of looping forever.

Carbonite owns only the *coordination* (try, see what failed, recompute, retry,
give up); the distributed layer supplies the closures that know how to attempt the
shuffle round and how to regenerate a lost partition on a live worker. Keeping the
loop here means the policy and the give-up semantics are one tested thing, reused
by every shuffle shape.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from batcher._internal import events
from batcher._internal.errors import ResourceError

__all__ = ["RecoveryPolicy", "ShuffleRecovery"]

# Ceiling on one backoff sleep, however many rounds have elapsed. `base * 2**round` is
# unbounded in the exponent, so a policy configured with a generous base and a generous
# attempt budget can put a reducer to sleep for longer than the query it is recovering —
# and a worker that is coming back does so on cluster-restart timescales, not exponential
# ones. Capping keeps the decorrelation the backoff exists for while bounding the wait.
_MAX_BACKOFF_S = 30.0

_Result = TypeVar("_Result")
_Failed = TypeVar("_Failed")


@dataclass(frozen=True, slots=True)
class RecoveryPolicy:
    """How hard Carbonite tries to recover a shuffle from worker loss.

    `max_attempts` bounds the recompute→retry cycles; a shuffle that still has
    unreachable inputs after that many rounds is treated as unrecoverable.
    `backoff_base_s` is the base of an exponential backoff slept between rounds, so
    a flaky cluster is not retried in a tight loop (0 disables the sleep). The backoff
    carries *equal jitter*, so a correlated preemption wave (many reducers losing
    workers at once) does not retry in lockstep and stampede the survivors.
    """

    max_attempts: int = 3
    backoff_base_s: float = 0.0

    def backoff_s(self, round_idx: int) -> float:
        """How long to wait before retry `round_idx` (0 for the first).

        Exponential with *equal jitter* (`half + U[0, half]`): at least half the backoff is
        kept, while a wave of failures that happened together does not retry together.

        Args:
            round_idx: How many retries came before this one.

        Returns:
            Seconds to wait, `0.0` when backoff is off.
        """
        if self.backoff_base_s <= 0:
            return 0.0
        half = min(self.backoff_base_s * (2**round_idx), _MAX_BACKOFF_S) / 2.0
        return half + random.uniform(0.0, half)


class ShuffleRecovery:
    """Runs a shuffle round under recompute-on-failure, policy-bounded.

    Construct one per shuffle; `run` drives the caller's `attempt`/`recompute`
    closures. `recomputes` counts how many recovery rounds were needed (0 on a
    clean run) — useful telemetry and a test hook.
    """

    def __init__(self, policy: RecoveryPolicy | None = None, *, label: str = "") -> None:
        """Build a recovery loop.

        Args:
            policy: How many rounds to try and how long to back off between them.
            label: Which shuffle this is (``aggregate``/``join``/``sort``/``window``).
                Carried on the events this loop publishes — without it a recompute is
                observable but unattributable, which on a plan with three shuffles is
                barely better than not seeing it.
        """
        self._policy = policy or RecoveryPolicy()
        self._label = label
        self.recomputes = 0

    def run(
        self,
        attempt: Callable[[], tuple[_Result, _Failed]],
        recompute: Callable[[_Failed], None],
    ) -> _Result:
        """Drive `attempt` until it reports no failures, recomputing in between.

        `attempt()` runs one shuffle round and returns `(result, failed)`, where a
        falsy `failed` means every input was reached (done — `result` is returned).
        `recompute(failed)` regenerates the unreachable inputs on a live worker.
        After `max_attempts` exhausted rounds, raises `ResourceError`.
        """
        failed: _Failed | None = None
        for round_idx in range(self._policy.max_attempts):
            result, failed = attempt()
            if not failed:
                return result
            # Recompute only when another attempt will actually consume it. On the final
            # round the loop exits straight into `ResourceError`, so regenerating the lost
            # partitions on live workers — the most expensive step in recovery — is pure
            # waste, and it perturbs the surviving workers on the way to failing anyway.
            if round_idx + 1 >= self._policy.max_attempts:
                break
            recompute(failed)
            self.recomputes += 1
            # The one signal that distinguishes "this query transparently survived worker
            # loss" from "this query was mysteriously slow". Published per *failure*, so it
            # costs nothing on the clean path.
            events.publish(
                events.RECOVERY,
                name=self._label,
                event="recompute",
                shuffle=self._label,
                round=round_idx,
                attempt_budget=self._policy.max_attempts,
                failed=str(failed),
            )
            # Wait before the next round so a flaky network/cluster is not hammered in a
            # tight recompute→retry loop, nor the survivors stampeded.
            wait = self._policy.backoff_s(round_idx)
            if wait > 0:
                time.sleep(wait)
        events.publish(
            events.RECOVERY,
            name=self._label,
            event="give_up",
            shuffle=self._label,
            round=self._policy.max_attempts,
            attempt_budget=self._policy.max_attempts,
            failed=str(failed),
        )
        raise ResourceError(
            f"shuffle did not recover after {self._policy.max_attempts} attempts "
            f"(still unreachable: {failed})"
        )
