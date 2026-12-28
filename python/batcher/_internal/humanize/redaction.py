"""Takes credentials out of text that is about to be recorded or shown.

For text somebody else wrote: a SQL statement, a setting that holds a URI. It errs towards removing
too much, and its cost grows with the length of the text and nothing else.
"""

from __future__ import annotations

import re

__all__ = ["without_secrets"]

_HIDDEN = "<redacted>"
#: Where a URL inside other text ends.
_URL_END = re.compile(r"[\s'\"`<>]")
#: `password = 'x'`, `token: x`, and SQL's `SECRET 'x'`, which has no sign between the two.
_NAMED = re.compile(
    r"\b([a-z_]{0,30}(?:password|passwd|pwd|secret|token|api_?key|access_?key|key_?id|credentials?)"
    r"[a-z_]{0,20}\s{0,4}(?:=>|=|:|(?=['\"]))\s{0,4})"
    r"('[^']*'?|\"[^\"]*\"?|[^\s,;)'\"]+)",
    re.I,
)


def without_secrets(text: str) -> str:
    """`text` with URL credentials, URL parameters and named secrets removed.

    Examples:
        .. doctest::

            >>> from batcher._internal.humanize.redaction import without_secrets
            >>> without_secrets("read 'https://me:p@ss/9@host/x?sig=abc' now")
            "read 'https://<redacted>@host/x?<redacted>' now"
            >>> without_secrets("PASSWORD 'hunter2', region = 'eu'")
            "PASSWORD <redacted>, region = 'eu'"

    Args:
        text: Any text.

    Returns:
        The text without them. A URL keeps its scheme, host and path.
    """
    out, at = [], 0
    while (mark := text.find("://", at)) >= 0:
        start = mark + 3
        end = found.start() if (found := _URL_END.search(text, start)) else len(text)
        out += [text[at:start], _bare(text[start:end])]
        at = end
    out.append(text[at:])
    return _NAMED.sub(lambda m: m[1] + _HIDDEN, "".join(out))


def _bare(rest: str) -> str:
    """What follows a URL's `://`, without its user info, parameters and fragment.

    The user info is everything up to the *last* `@`, since a password may hold any of `@/?#`.
    """
    login, at, place = rest.rpartition("@")
    cut = min((i for i in (place.find("?"), place.find("#")) if i >= 0), default=len(place))
    tail = f"{place[cut]}{_HIDDEN}" if cut < len(place) else ""
    return f"{_HIDDEN}@{place[:cut]}{tail}" if at and login else f"{place[:cut]}{tail}"
