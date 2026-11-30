"""The rules of the layers, checked on the imports of the source files.

- An interface only reads its input, calls the application, and writes its output: it imports
  nothing of the package but :mod:`application` and its own modules.
- The domain is the innermost layer: it imports nothing of the package but :mod:`common`.
- The files know only their documents: :mod:`io` imports nothing of the package but
  :mod:`common`; the application translates the documents into the domain.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import satedge_workflow_scheduler

PACKAGE = "satedge_workflow_scheduler"
ROOT = Path(satedge_workflow_scheduler.__file__).parent


def _imports_of_the_package(file: Path) -> set[str]:
    """The modules of the package that ``file`` imports, as dotted names after the package."""
    tree = ast.parse(file.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
            if node.module == PACKAGE:
                modules = [f"{PACKAGE}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        names |= {
            m.removeprefix(f"{PACKAGE}.")
            for m in modules
            if m.startswith(f"{PACKAGE}.")
        }
    return names


def _files(layer: str) -> list[Path]:
    return sorted((ROOT / layer).rglob("*.py"))


def _layer(module: str) -> str:
    return module.split(".")[0]


@pytest.mark.parametrize(
    "file", _files("interface"), ids=lambda f: str(f.relative_to(ROOT))
)
def test_an_interface_imports_only_the_application(file: Path) -> None:
    outside = {
        m
        for m in _imports_of_the_package(file)
        if _layer(m) not in {"application", "interface"}
    }
    assert not outside, f"{file.relative_to(ROOT)} imports {sorted(outside)}"


@pytest.mark.parametrize(
    "file", _files("domain"), ids=lambda f: str(f.relative_to(ROOT))
)
def test_the_domain_imports_only_common(file: Path) -> None:
    outside = {
        m
        for m in _imports_of_the_package(file)
        if _layer(m) not in {"common", "domain"}
    }
    assert not outside, f"{file.relative_to(ROOT)} imports {sorted(outside)}"


@pytest.mark.parametrize("file", _files("io"), ids=lambda f: str(f.relative_to(ROOT)))
def test_the_files_import_only_common(file: Path) -> None:
    outside = {
        m for m in _imports_of_the_package(file) if _layer(m) not in {"common", "io"}
    }
    assert not outside, f"{file.relative_to(ROOT)} imports {sorted(outside)}"
