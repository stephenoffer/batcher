"""Lets a layer answer a question asked from one that may not import it.

`observe` serves the dashboard and is neutral: it cannot import the executor or the optimizer. The
layer that knows an answer provides a function here under a name, and whoever needs it asks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["ask", "provide"]

_answers: dict[str, Callable[..., Any]] = {}


def provide(name: str, answer: Callable[..., Any]) -> None:
    """Answer `ask(name, ...)` with `answer` from now on."""
    _answers[name] = answer


def ask(name: str, *args: Any, default: Any = None) -> Any:
    """Call what was provided under `name`.

    Args:
        name: The question.
        *args: What it takes.
        default: The answer when nothing has provided one yet.

    Returns:
        The answer, or `default`.
    """
    answer = _answers.get(name)
    return default if answer is None else answer(*args)
