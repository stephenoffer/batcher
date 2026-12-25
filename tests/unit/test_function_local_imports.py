"""Every `from batcher...` import inside a function must name something that exists.

An import at the top of a module fails as soon as the module loads. One inside a function fails
only when that function runs, so a helper that moves leaves a path broken with nothing to show
it. On the device tier that error is caught and the query is answered by the CPU engine.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import batcher
from batcher._internal.errors import MissingDependencyError

pytestmark = pytest.mark.unit

_ROOT = Path(batcher.__file__).parent


def _local_imports(tree: ast.Module) -> list[ast.ImportFrom]:
    """The `from x import y` statements inside function bodies."""
    functions = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef))
    found = {id(n): n for f in functions for n in ast.walk(f) if isinstance(n, ast.ImportFrom)}
    return list(found.values())


def _target(node: ast.ImportFrom, package: tuple[str, ...]) -> str:
    """The absolute module an import names, with a relative one resolved against `package`."""
    if not node.level:
        return node.module or ""
    base = package[: len(package) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def _resolves(module: str, name: str) -> bool:
    try:
        if hasattr(importlib.import_module(module), name):
            return True
        importlib.import_module(f"{module}.{name}")
    except MissingDependencyError:
        return True  # an optional extra is not installed, so there is nothing to check
    except ModuleNotFoundError as exc:
        return not (exc.name or "").startswith("batcher")
    return True


def test_every_function_local_import_resolves():
    checked, broken = 0, []
    for path in sorted(_ROOT.rglob("*.py")):
        package = ("batcher", *path.relative_to(_ROOT).parts[:-1])
        for node in _local_imports(ast.parse(path.read_text(encoding="utf-8"))):
            module = _target(node, package)
            if module.split(".")[0] != "batcher":
                continue
            for alias in node.names:
                checked += 1
                if not _resolves(module, alias.name):
                    where = f"{path.relative_to(_ROOT)}:{node.lineno}"
                    broken.append(f"{where} imports {alias.name} from {module}")
    assert checked > 1000, "the walk found too few imports to mean anything"
    assert not broken, "\n".join(broken)
