"""Reading and writing of text files, with errors that name the file.

Every access to the file system of the package goes through here, so that an ``OSError`` never
leaves :mod:`satedge_workflow_scheduler.io` untranslated.
"""

from __future__ import annotations

from pathlib import Path

from satedge_workflow_scheduler.io.errors import DocumentAccessError


def read_text(path: Path) -> str:
    """The content of the UTF-8 file at ``path``.

    Raises:
        DocumentAccessError: If the file does not exist or cannot be read.
    """
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise DocumentAccessError(
            f"cannot read {path}: {error.strerror or error}"
        ) from error


def write_text(path: Path, text: str) -> None:
    """Write ``text`` to the UTF-8 file at ``path``, creating its folder.

    Raises:
        DocumentAccessError: If the folder cannot be created or the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as error:
        raise DocumentAccessError(
            f"cannot write {path}: {error.strerror or error}"
        ) from error
