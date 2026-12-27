"""Runs the dashboard's own JavaScript modules inside a Python test.

QuickJS executes modern JavaScript but its Python binding has no module loader, so `load` wraps
each file in a function and hands it what it imports. The code that runs is the shipped text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[2] / "python" / "batcher" / "observe" / "assets"
SCRIPTS = sorted((ASSETS / "js").rglob("*.js"))

_IMPORT = re.compile(r"^import (\{[^}]*\}|\* as \w+) from '([^']+)';$", re.M)
_EXPORT = re.compile(r"^export (?:async )?(?:const|let|function|class) ([\w$]+)", re.M)

#: The browser globals the modules touch while loading or formatting. Nothing here draws.
_BROWSER = """
var store = {}, localStorage = {getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = String(v); }};
var location = {hash: ''}, document = {addEventListener() {}, querySelector() { return null; }};
var history = {replaceState(a, b, u) { location.hash = u; }}, dispatchEvent = () => {}, HashChangeEvent = function () {};
class URLSearchParams {
  constructor(from = '') { this.list = Array.isArray(from) ? from : typeof from === 'object' ? Object.entries(from) : from.split('&').filter(Boolean).map(p => p.split('=').map(x => decodeURIComponent(x.replace(/\\+/g, ' ')))); }
  set(k, v) { this.list = this.list.filter(([n]) => n !== k); this.list.push([k, String(v)]); }
  [Symbol.iterator]() { return this.list[Symbol.iterator](); }
  toString() { return this.list.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&'); }
}
"""  # noqa: E501


def imports(path: Path) -> list[tuple[str, Path]]:
    """Each import in a module, as its binding and the file it names."""
    return [
        (what, (path.parent / where).resolve()) for what, where in _IMPORT.findall(path.read_text())
    ]


def exports(path: Path) -> set[str]:
    """The names a module exports."""
    return set(_EXPORT.findall(path.read_text()))


class Modules:
    """A JavaScript context holding one module and everything it imports."""

    def __init__(self, *names: str) -> None:
        self._context = pytest.importorskip("quickjs").Context()
        self._context.eval(_BROWSER)
        self._loaded: dict[Path, str] = {}
        for name in names:
            variable = self._load((ASSETS / "js" / name).resolve())
            self._context.eval(f"var {Path(name).stem.replace('-', '_')} = {variable};")

    def _load(self, path: Path) -> str:
        if path not in self._loaded:
            bound = "".join(
                f"const {what.removeprefix('* as ')} = {self._load(where)};\n".replace(" as ", ": ")
                for what, where in imports(path)
            )
            body = re.sub(r"^export ", "", _IMPORT.sub("", path.read_text()), flags=re.M)
            variable = self._loaded[path] = f"module_{len(self._loaded)}"
            names = ", ".join(sorted(exports(path)))
            self._context.eval(
                f"var {variable} = (() => {{\n{bound}{body}\nreturn {{{names}}};\n}})();"
            )
        return self._loaded[path]

    def __call__(self, expression: str):
        """Evaluate an expression and return its value."""
        return json.loads(self._context.eval(f"JSON.stringify([{expression}])"))[0]
