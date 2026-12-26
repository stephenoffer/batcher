"""Training windows over a demonstration: action chunks and observation history.

A chunking policy (ACT, Diffusion Policy, a vision-language-action model) is trained on one
observation paired with the next *H* actions, and often the last few observations too. Both
are the same operation, a column read at fixed row offsets within its own episode, so both
are window expressions the engine runs rather than a dataset class that indexes files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from batcher._internal.errors import PlanError
from batcher.plan.expr_ir import Expr, col, when
from batcher.plan.expr_ir.constructors import array, count
from batcher.plan.expr_ir.nodes import first_value, last_value, row_number

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["action_chunks", "delta_windows"]


def _rows(offset: float, fps: float | None) -> int:
    """An offset as a number of rows, refusing one that falls between two of them."""
    rows = offset if fps is None else offset * fps
    if abs(rows - round(rows)) > 1e-3:
        unit = "rows" if fps is None else f"seconds at {fps} rows a second"
        raise PlanError(f"an offset of {offset} {unit} is not a whole number of rows")
    return round(rows)


def delta_windows(
    ds: Dataset,
    deltas: Mapping[str, Sequence[float]],
    *,
    fps: float | None = None,
    by: str | Sequence[str] = "episode_index",
    order_by: str = "frame_index",
    pad: Literal["edge", "null", "drop"] = "edge",
) -> Dataset:
    """Replace columns with their values at several row offsets in the same episode.

    ``{"action": range(16)}`` reads this step's action and the next 15.
    ``{"observation.state": [-1, 0]}`` reads the previous state and this one. A window never
    reaches into a neighbouring episode.

    Args:
        ds: The steps, one row each.
        deltas: For each column, the row offsets to read, in output order.
        fps: Read `deltas` as seconds rather than rows, at this many rows a second. This is how
            LeRobot writes its ``delta_timestamps``.
        by: Column(s) identifying an episode.
        order_by: The column ordering steps within an episode.
        pad: What a window past either end of the episode holds. ``"edge"`` repeats the
            episode's first or last value and adds a ``<column>_is_pad`` list marking the
            repeats, so a loss can mask them. ``"null"`` leaves nulls. ``"drop"`` keeps
            only the steps whose every window is complete.

    Returns:
        The dataset with each named column turned into a list, one element per offset.

    Raises:
        PlanError: If a column is missing, a list of offsets is empty, `pad` is unknown, or an
            offset is not a whole number of rows.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import delta_windows
            >>> steps = bt.from_pydict(
            ...     {"episode_index": [0, 0, 1], "frame_index": [0, 1, 0], "s": [1.0, 2.0, 9.0]}
            ... )
            >>> out = delta_windows(steps, {"s": [-1, 0]}, pad="null")
            >>> out.sort("episode_index", "frame_index").to_pydict()["s"]
            [[None, 1.0], [1.0, 2.0], [None, 9.0]]
    """
    if pad not in ("edge", "null", "drop"):
        raise PlanError(f'pad must be "edge", "null" or "drop", got {pad!r}')
    keys = [by] if isinstance(by, str) else list(by)
    missing = [c for c in (*keys, order_by, *deltas) if c not in ds.columns]
    if missing:
        raise PlanError(f"no column(s) {missing}; available: {sorted(ds.columns)}")
    offsets = {name: [_rows(o, fps) for o in wanted] for name, wanted in deltas.items()}
    if not offsets or not all(offsets.values()):
        raise PlanError("each column needs at least one row offset")

    over = {"partition_by": keys, "order_by": order_by}
    helpers: dict[str, Expr] = {}
    for i, (name, wanted) in enumerate(offsets.items()):
        helpers |= {f"__v{i}_{o}": col(name).shift(-o).over(**over) for o in set(wanted) - {0}}
        if pad == "edge" and min(wanted) < 0:
            helpers[f"__first{i}"] = first_value(name).over(**over)
        if pad == "edge" and max(wanted) > 0:
            helpers[f"__last{i}"] = last_value(name).over(**over, frame=(None, None))
    # A shifted value cannot say whether the step existed, since the value itself may be
    # null. The row's place in its episode can, for every offset at once.
    helpers["__at"] = row_number().over(**over)
    helpers["__rows"] = count().over(partition_by=keys)
    out = ds.with_columns(**helpers)

    def gone(o: int) -> Expr:
        """Whether the step `o` rows from this one is outside its episode."""
        return col("__at") + o > col("__rows") if o >= 0 else col("__at") + o < 1

    columns = {}
    for i, (name, wanted) in enumerate(offsets.items()):
        items = []
        for o in wanted:
            value = col(name) if o == 0 else col(f"__v{i}_{o}")
            if pad == "edge" and o != 0:
                edge = col(f"__{'last' if o > 0 else 'first'}{i}")
                value = when(gone(o)).then(edge).otherwise(value)
            items.append(value)
        columns[name] = array(*items)
        if pad == "edge":
            columns[f"{name}_is_pad"] = array(*(gone(o) for o in wanted))
    if pad == "drop":
        reach = {o for wanted in offsets.values() for o in wanted}
        out = out.filter(~gone(min(*reach, 0)) & ~gone(max(*reach, 0)))
    clash = sorted((set(columns) - set(offsets)) & set(ds.columns))
    if clash:
        raise PlanError(f"column(s) {clash} already exist and would be overwritten")
    added = [c for c in columns if c not in ds.columns]
    return out.with_columns(**columns).select(*ds.columns, *added)


def action_chunks(
    ds: Dataset,
    horizon: int,
    *,
    action: str = "action",
    by: str | Sequence[str] = "episode_index",
    order_by: str = "frame_index",
    pad: Literal["edge", "null", "drop"] = "edge",
) -> Dataset:
    """Pair every step with the `horizon` actions that start at it.

    The training target of a chunking policy. A shorthand for `delta_windows` with
    ``{action: range(horizon)}``.

    Args:
        ds: The steps, one row each.
        horizon: How many actions a chunk holds, this step's included.
        action: The action column, a number or a vector per step.
        by: Column(s) identifying an episode.
        order_by: The column ordering steps within an episode.
        pad: How a chunk running past the end of the episode is filled. See `delta_windows`.

    Returns:
        The dataset with `action` turned into a list of `horizon` actions.

    Raises:
        PlanError: If `horizon` is not positive or a column is missing.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import action_chunks
            >>> steps = bt.from_pydict(
            ...     {"episode_index": [0, 0, 0], "frame_index": [0, 1, 2], "action": [1, 2, 3]}
            ... )
            >>> out = action_chunks(steps, 2).sort("frame_index").to_pydict()
            >>> out["action"]
            [[1, 2], [2, 3], [3, 3]]
            >>> out["action_is_pad"]
            [[False, False], [False, False], [False, True]]
    """
    if horizon < 1:
        raise PlanError(f"horizon must be at least 1, got {horizon}")
    return delta_windows(ds, {action: range(horizon)}, by=by, order_by=order_by, pad=pad)
