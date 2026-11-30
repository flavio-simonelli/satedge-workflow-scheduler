"""Reading of a file into a document, in any of the formats of :mod:`.codecs`.

The text is parsed into plain data, then the data is validated against the model of the
document. An error names the file and, for a document that does not match its model, the field
that is wrong, such as ``requests[0].tasks``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ValidationError

from satedge_workflow_scheduler.io.codecs import Codec
from satedge_workflow_scheduler.io.errors import DocumentAccessError, DocumentError


def read_document[Doc: BaseModel](path: Path, model: type[Doc], codec: Codec) -> Doc:
    """The document of type ``model`` in the file at ``path``, written in ``codec``.

    Raises:
        DocumentAccessError: If the file cannot be read.
        DocumentError: If the file is not valid in ``codec``, or does not match ``model``.
    """
    text = _read_text(path)
    try:
        data = codec.loads(text)
    except codec.syntax_error as error:
        raise DocumentError(f"{path}: invalid {codec.name}: {error}") from error
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise DocumentError(_describe(path, error)) from error


def _read_text(path: Path) -> str:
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


def _describe(path: Path, error: ValidationError) -> str:
    """One line per problem, each with the file and the field it concerns."""
    return "\n".join(
        f"{path}: {_field(problem['loc'])}: {problem['msg']}"
        for problem in error.errors()
    )


def _field(location: tuple[int | str, ...]) -> str:
    """The location of a problem as a path, such as ``requests[0].tasks``."""
    text = ""
    for part in location:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else part
    return text or "(document)"
