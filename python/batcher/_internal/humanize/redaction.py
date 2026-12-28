"""Takes credentials out of what is about to be recorded or shown.

For values somebody else wrote: a SQL statement, a setting, a table's address. Telling a secret from
ordinary text by its position cannot be done reliably across SQL dialects, so `sql_without_secrets`
does not try: a statement that mentions one loses every quoted value it has. All of it takes time in
proportion to the length of the text.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

__all__ = [
    "HIDDEN",
    "QUOTED",
    "relation_name",
    "setting_without_secrets",
    "sql_without_secrets",
    "uri_without_secrets",
]

HIDDEN = "<redacted>"

#: Words that say a secret is near, wherever they are in a name.
_WORD = (
    r"(?:passw|passphrase|\bpass\b|pwd|secret|token|credential|authoriz|bearer|"
    r"api_?key|access_?key|private_?key|account_?key|key_?id|signature)"
)
_SENSITIVE = re.compile(_WORD, re.I)
#: A value given without quotes, as in a connection string or `SET token = x`.
_BARE_VALUE = re.compile(
    rf"({_WORD}\w{{0,40}}['\"]?\s{{0,40}}(?::=|=>|=|:)\s{{0,40}})[^\s,;)]+", re.I
)
#: Comments and quoted text. A quote inside a comment does not open a string, so both are read.
QUOTED = re.compile(
    r"--[^\n]*|/\*.*?(?:\*/|\Z)|'(?:[^']|'')*(?:'|\Z)|\"(?:[^\"]|\"\")*(?:\"|\Z)|`[^`]*(?:`|\Z)",
    re.S,
)
#: An address outside quotes, or inside quotes this did not recognise.
_ADDRESS = re.compile(r"[a-z][a-z0-9+.-]{0,30}://[^\s'\"`;,)]+", re.I)
#: What a name of a table, a file or a column is made of. Text with anything else in it, such as a
#: source defined by a query or narrowed by a filter, can hold values from the data.
_PLAIN = re.compile(r"[\w./:@*%+~#,=&? -]+")
_QUERY = re.compile(r"\b(select|with|from|where|call|exec|execute|show|values|and|or)\b", re.I)
#: The version some table formats put after an address, which is not a login.
_VERSION = re.compile(r"@[\w.-]{1,64}\Z")
#: What some dialects read one way and others another, so where a string ends is not certain:
#: backslash escapes, dollar quotes, and comments that begin with `#` or `//` or hold another.
_UNSURE = re.compile(r"\\['\"]|\$\w*\$|#|//|/\*(?:[^*]|\*(?!/))*/\*")


def uri_without_secrets(uri: str) -> str:
    """An address without its user info, parameters and fragment.

    Examples:
        .. doctest::

            >>> from batcher._internal.humanize.redaction import uri_without_secrets
            >>> uri_without_secrets("https://me:p@ss/9@host/x?sig=abc")
            'https://<redacted>@host/x?<redacted>'

    Args:
        uri: One whole address. Text without a scheme is returned as it is, unless it is a
            connection string that names a secret.

    Returns:
        The address. The user info is everything up to the *last* `@`, because a password can
        hold any character.
    """
    scheme, mark, rest = uri.partition("://")
    if not mark:
        return HIDDEN if _SENSITIVE.search(uri) and "=" in uri else uri
    login, at, place = rest.rpartition("@")
    cut = min((i for i in (place.find("?"), place.find("#")) if i >= 0), default=len(place))
    tail = f"{place[cut]}{HIDDEN}" if cut < len(place) else ""
    return f"{scheme}://{f'{HIDDEN}@' if at and login else ''}{place[:cut]}{tail}"


def relation_name(name: str) -> str:
    """What a table or a file is called, or a stand-in when the name holds more than a name.

    A source read by a query is identified by the query's text, and a filtered one by its filter.
    Both can hold values from the data.

    Examples:
        .. doctest::

            >>> from batcher._internal.humanize.redaction import relation_name
            >>> relation_name("s3://bucket/orders@v5")
            's3://bucket/orders@v5'
            >>> relation_name("sqlite3:9f2c:SELECT * FROM t WHERE ssn = '1'")
            'source 5adfee'

    Args:
        name: The name, without the format it is read as.

    Returns:
        The name without credentials, or ``source`` and a short id that tells two apart.
    """
    words = _QUERY.findall(name) if " " in name.strip() else ()
    if not _PLAIN.fullmatch(name) or words:
        return f"source {hashlib.blake2b(name.encode(), digest_size=3).hexdigest()}"
    version = found[0] if (found := _VERSION.search(name)) else ""
    place = name.removesuffix(version)
    login = place.partition("://")[2].partition("/")[0]
    if version and "@" not in place and ":" not in login:
        return uri_without_secrets(place) + version
    return uri_without_secrets(name)


def setting_without_secrets(name: str, value: Any) -> Any:
    """A setting's value, hidden when its name says it is a secret.

    Args:
        name: The setting's full name. Everything under `env_vars` is hidden: that is where
            credentials for workers are put, under names of the user's own choosing.
        value: Its value.

    Returns:
        The value, with any address in it cleaned as `uri_without_secrets` does.
    """
    if isinstance(value, dict):
        return {k: setting_without_secrets(f"{name}.{k}", v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [setting_without_secrets(name, v) for v in value]
    if not isinstance(value, str) or not value:
        return value
    if ".env_vars" in name or _SENSITIVE.search(name):
        return HIDDEN
    return uri_without_secrets(value)


def sql_without_secrets(text: str) -> str:
    """A SQL statement that is safe to keep.

    Examples:
        .. doctest::

            >>> from batcher._internal.humanize.redaction import sql_without_secrets
            >>> sql_without_secrets("SELECT a FROM t WHERE k = 'x'")
            "SELECT a FROM t WHERE k = 'x'"
            >>> sql_without_secrets("SELECT a FROM read('https://me:pw@host/x')")
            "SELECT a FROM read('https://<redacted>@host/x')"
            >>> sql_without_secrets("CREATE SECRET s (SECRET 'x', REGION 'eu')")
            'CREATE SECRET s (SECRET <redacted>, REGION <redacted>)'

    Args:
        text: The statement.

    Returns:
        The statement. One that mentions a password, a token or the like loses every quoted value
        and every comment. One that does so and is written in a way that dialects read differently
        is cut at its first quote.
    """
    if not _SENSITIVE.search(text):
        text = QUOTED.sub(_clean_address, text)
        return _ADDRESS.sub(lambda m: uri_without_secrets(m[0]), text)
    if _UNSURE.search(text):
        first = min((i for i in map(text.find, "'\"`$#") if i >= 0), default=len(text))
        first = min(first, *(i if i >= 0 else first for i in (text.find("//"), text.find("/*"))))
        text = text[:first] + (HIDDEN if first < len(text) else "")
    else:
        text = QUOTED.sub(lambda m: "" if m[0][0] in "-/" else HIDDEN, text)
    return _BARE_VALUE.sub(lambda m: m[1] + HIDDEN, text)


def _clean_address(quoted: re.Match[str]) -> str:
    """Quoted text or a comment, with an address in it cleaned."""
    text = quoted[0]
    if "://" not in text:
        return text
    mark = text[0] if text[0] in "'\"`" else ""
    inside = text.strip(mark) if mark else text
    return f"{mark}{uri_without_secrets(inside)}{mark}"
