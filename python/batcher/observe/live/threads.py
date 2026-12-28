"""Where every Python thread of this process is right now.

For a query that seems stuck. Only the Python side is visible: a thread inside the engine shows the
call that entered it. Places are listed and source text is not, because a line can hold a literal.
"""

from __future__ import annotations

import sys
import threading
import traceback
from typing import Any

__all__ = ["thread_stacks"]

_MAX_FRAMES = 40


def thread_stacks() -> list[dict[str, Any]]:
    """Every live thread's name and stack, innermost call last. The main thread comes first."""
    frames = sys._current_frames()
    here = threading.get_ident()
    out = []
    for thread in threading.enumerate():
        frame = frames.get(thread.ident or -1)
        if frame is None or thread.ident == here:  # `here` is only this request being answered
            continue
        stack = traceback.extract_stack(frame, limit=None)[-_MAX_FRAMES:]
        out.append(
            {
                "name": thread.name,
                "main": thread is threading.main_thread(),
                "dashboard": "batcher-ui" in thread.name or "process_request" in thread.name,
                "stack": [f"{f.filename}:{f.lineno}, in {f.name}" for f in stack],
            }
        )
    return sorted(out, key=lambda t: (not t["main"], t["dashboard"], t["name"]))
