"""Reading of YAML and JSON files into documents, with errors that name the file and the field."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from satedge_workflow_scheduler.io.errors import DocumentError
from satedge_workflow_scheduler.io.textfile import read_text


def read_document[Doc: BaseModel](path: Path, model: type[Doc]) -> Doc:
    """The document of type ``model`` in the YAML file at ``path``.

    Raises:
        DocumentError: If the file cannot be read or parsed, or does not match ``model``.
    """
    text = read_text(path)
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise DocumentError(f"{path}: invalid YAML: {error}") from error
    try:
        return model.model_validate(raw)
    except ValidationError as error:
        raise DocumentError(describe_validation_error(path, error)) from error


def describe_validation_error(path: Path, error: ValidationError) -> str:
    """One line per problem, with the path of the field, such as ``requests[0].tasks``."""
    lines = []
    for problem in error.errors():
        lines.append(f"{path}: {_location(problem['loc'])}: {problem['msg']}")
    return "\n".join(lines)


def _location(loc: tuple[int | str, ...]) -> str:
    text = ""
    for part in loc:
        if isinstance(part, int):
            text += f"[{part}]"
        elif text:
            text += f".{part}"
        else:
            text = part
    return text or "(document)"


def read_json_document[Doc: BaseModel](path: Path, model: type[Doc]) -> Doc:
    """The document of type ``model`` in the JSON file at ``path``.

    Raises:
        DocumentError: If the file cannot be read, is not valid JSON, or does not match ``model``.
    """
    text = read_text(path)
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        raise DocumentError(describe_validation_error(path, error)) from error
