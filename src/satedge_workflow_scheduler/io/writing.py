"""Writing of documents as YAML and JSON files."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

from satedge_workflow_scheduler.io.textfile import write_text


def write_yaml_document(path: Path, document: BaseModel) -> None:
    """Write ``document`` as a YAML file at ``path``, creating its folder.

    Raises:
        DocumentAccessError: If the folder cannot be created or the file cannot be written.
    """
    data = document.model_dump(mode="json")
    write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def write_json_document(path: Path, document: BaseModel) -> None:
    """Write ``document`` as a JSON file at ``path``, creating its folder.

    Raises:
        DocumentAccessError: If the folder cannot be created or the file cannot be written.
    """
    write_text(path, document.model_dump_json(indent=2) + "\n")
