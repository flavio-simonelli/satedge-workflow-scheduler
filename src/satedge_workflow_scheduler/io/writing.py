"""Writing of a document as a file, in any of the formats of :mod:`.codecs`."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from satedge_workflow_scheduler.io.codecs import Codec
from satedge_workflow_scheduler.io.errors import DocumentAccessError


def write_document(path: Path, document: BaseModel, codec: Codec) -> None:
    """Write ``document`` at ``path`` in ``codec``, creating its folder.

    Raises:
        DocumentAccessError: If the folder cannot be created or the file cannot be written.
    """
    text = codec.dumps(document.model_dump(mode="json"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as error:
        raise DocumentAccessError(
            f"cannot write {path}: {error.strerror or error}"
        ) from error
