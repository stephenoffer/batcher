"""Rollouts: the targets reinforcement learning trains on, and how an evaluation scored.

A rollout is a table with a row per environment step, so a return is a window over the rest of
the episode. Each function here is a composition of window and aggregate expressions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import TYPE_CHECKING

from batcher._internal.errors import PlanError
from batcher.plan.expr_ir import Expr, col, when
from batcher.plan.expr_ir.nodes import lead, row_number

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["advantages", "discounted_returns", "success_rate"]


def _episode(ds: Dataset, by: str | Sequence[str], needed: Sequence[str]) -> list[str]:
    keys = [by] if isinstance(by, str) else list(by)
    missing = [c for c in (*keys, *needed) if c not in ds.columns]
    if missing:
        raise PlanError(f"no column(s) {missing}; available: {sorted(ds.columns)}")
    return keys


def _fraction(value: float, name: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise PlanError(f"{name} must be between 0 and 1, got {value}")
    return float(value)


def _discounted_sum(name: str, rate: float, keys: list[str], order_by: str) -> Expr:
    """``x[t] + rate * x[t+1] + rate^2 * x[t+2] + ...`` to the end of the episode.

    Read backwards, the sum is an exponentially weighted mean times the total of its weights.
    That form has no power of `rate` to underflow on a long episode and nothing to cancel.
    """
    back = {"partition_by": keys, "order_by": order_by, "descending": True}
    if rate == 0.0:
        return col(name)
    if rate == 1.0:
        return col(name).sum().over(**back)
    left = row_number().over(**back).cast("float64")
    weights = (1.0 - (left * math.log(rate)).exp()) / (1.0 - rate)
    return col(name).ewm_mean(alpha=1.0 - rate).over(**back) * weights


def discounted_returns(
    ds: Dataset,
    reward: str = "reward",
    *,
    gamma: float = 0.99,
    by: str | Sequence[str] = "episode_index",
    order_by: str = "frame_index",
    output_column: str = "return",
) -> Dataset:
    """Add each step's discounted return: its reward plus everything the episode earns after it.

    Args:
        ds: The rollouts, one row per environment step.
        reward: The reward column. A null reward counts as zero.
        gamma: The discount, from 0 to 1.
        by: Column(s) identifying an episode.
        order_by: The column ordering steps within an episode.
        output_column: The column to add.

    Returns:
        The dataset with the return added.

    Raises:
        PlanError: If a column is missing or `gamma` is outside 0 to 1.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import discounted_returns
            >>> steps = bt.from_pydict(
            ...     {"episode_index": [0] * 3, "frame_index": [0, 1, 2], "reward": [0.0, 0.0, 1.0]}
            ... )
            >>> out = discounted_returns(steps, gamma=0.5).sort("frame_index")
            >>> [round(v, 9) for v in out.to_pydict()["return"]]
            [0.25, 0.5, 1.0]
    """
    rate = _fraction(gamma, "gamma")
    keys = _episode(ds, by, [reward, order_by])
    kept = [c for c in ds.columns if c != output_column]
    out = ds.with_columns(__r=col(reward).cast("float64").fill_null(0.0))
    out = out.with_columns(__out=_discounted_sum("__r", rate, keys, order_by))
    return out.select(*kept, **{output_column: col("__out")})


def advantages(
    ds: Dataset,
    reward: str = "reward",
    value: str = "value",
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    bootstrap: str | None = None,
    by: str | Sequence[str] = "episode_index",
    order_by: str = "frame_index",
) -> Dataset:
    """Add generalized advantage estimates and the value targets they imply.

    ``advantage`` is the discounted sum of the critic's one-step errors, and ``value_target`` is
    ``advantage + value``. These are the two columns PPO trains on.

    An episode that reached a terminal state is worth nothing after its last step. One that was
    cut off, by a time limit or the end of a rollout, is not, and treating the two alike teaches
    the critic that time limits are failures. Name the critic's value of the state after the cut
    in `bootstrap`, with zero for an episode that really ended.

    Args:
        ds: The rollouts, one row per environment step.
        reward: The reward column. A null reward counts as zero.
        value: The critic's value of the state each step started from. A null leaves the advantage
            null at that step and every one before it, since they all depend on it.
        gamma: The discount, from 0 to 1.
        lam: How far to trust the critic: 0 uses one step of reward, 1 the whole episode.
        bootstrap: A column whose value on an episode's last step is the value of the state
            after it. Other rows are not read. ``None`` treats every episode as finished.
        by: Column(s) identifying an episode.
        order_by: The column ordering steps within an episode.

    Returns:
        The dataset with ``advantage`` and ``value_target`` added.

    Raises:
        PlanError: If a column is missing, or `gamma` or `lam` is outside 0 to 1.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import advantages
            >>> steps = bt.from_pydict(
            ...     {
            ...         "episode_index": [0, 0],
            ...         "frame_index": [0, 1],
            ...         "reward": [0.0, 1.0],
            ...         "value": [0.5, 0.5],
            ...     }
            ... )
            >>> out = advantages(steps, gamma=1.0, lam=1.0).sort("frame_index")
            >>> out.select("advantage", "value_target").to_pydict()
            {'advantage': [0.5, 0.5], 'value_target': [1.0, 1.0]}
    """
    discount, decay = _fraction(gamma, "gamma"), _fraction(lam, "lam")
    extra = [] if bootstrap is None else [bootstrap]
    keys = _episode(ds, by, [reward, value, order_by, *extra])
    over = {"partition_by": keys, "order_by": order_by}
    after = 0.0 if bootstrap is None else col(bootstrap).cast("float64")
    out = ds.with_columns(
        __v=col(value).cast("float64"),
        __next=lead(col(value).cast("float64")).over(**over),
        __back=row_number().over(**over, descending=True),
    )
    follows = when(col("__back") == 1).then(after).otherwise(col("__next"))
    out = out.with_columns(
        __d=col(reward).cast("float64").fill_null(0.0) + discount * follows - col("__v")
    )
    # The sum skips a null, which would pass off a step with a gap after it as complete.
    gaps = col("__d").is_null().cast("int64").sum().over(**over, descending=True)
    out = out.with_columns(
        __a=_discounted_sum("__d", discount * decay, keys, order_by), __gaps=gaps
    )
    out = out.with_columns(__a=when(col("__gaps") == 0).then(col("__a")).otherwise(None))
    kept = [c for c in ds.columns if c not in ("advantage", "value_target")]
    return out.select(*kept, advantage=col("__a"), value_target=col("__a") + col("__v"))


def success_rate(
    episodes: Dataset,
    success: str = "success",
    *,
    by: str | Sequence[str] | None = None,
    confidence: float = 0.95,
) -> Dataset:
    """Score a policy evaluation: how often it succeeded, and how sure of that you can be.

    Fifty episodes say much less than they seem to: 45 successes out of 50 is anywhere from 79
    to 96 percent. The interval is Wilson's, which stays inside 0 to 1 and stays honest when a
    policy succeeds every time.

    Args:
        episodes: One row per evaluated episode.
        success: A boolean column, true for a success. Episodes with a null are not counted.
        by: Column(s) to score separately, such as the policy, the task or the scenario.
        confidence: The two-sided confidence level, strictly between 0 and 1.

    Returns:
        One row per group: ``episodes``, ``successes``, ``success_rate``, ``low`` and ``high``.

    Raises:
        PlanError: If a column is missing or `confidence` is not between 0 and 1.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import success_rate
            >>> runs = bt.from_pydict({"success": [True] * 45 + [False] * 5})
            >>> scored = success_rate(runs).to_pydict()
            >>> scored["success_rate"], round(scored["low"][0], 3), round(scored["high"][0], 3)
            ([0.9], 0.786, 0.957)
    """
    if not 0.0 < confidence < 1.0:
        raise PlanError(f"confidence must be strictly between 0 and 1, got {confidence}")
    keys = _episode(episodes, by or [], [success])
    hit = col(success).cast("bool").cast("int64")
    aggs = {"episodes": hit.count(), "successes": hit.sum()}
    counted = episodes.group_by(*keys).agg(**aggs) if keys else episodes.agg(**aggs)
    z2 = NormalDist().inv_cdf(0.5 + confidence / 2) ** 2
    n = col("episodes").cast("float64")
    rate = when(col("episodes") > 0).then(col("successes") / n).otherwise(None)
    counted = counted.with_columns(successes=col("successes").fill_null(0), success_rate=rate)
    p = col("success_rate")
    middle = (p + z2 / (2.0 * n)) / (1.0 + z2 / n)
    spread = (z2 * (p * (1.0 - p) / n + z2 / (4.0 * n * n))).sqrt() / (1.0 + z2 / n)
    return counted.with_columns(low=middle - spread, high=middle + spread)
