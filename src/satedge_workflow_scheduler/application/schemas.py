"""The JSON Schema of each kind of file the scheduler reads or writes.

A JSON Schema describes the fields of a document: editors use it to validate a file and to
suggest its fields while it is written. The scheduler itself does not read them.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from satedge_workflow_scheduler.io.documents import (
    ConstellationDoc,
    EpochDoc,
    RequestsDoc,
    ResultDoc,
    ScenarioDoc,
    SolverDoc,
    TimelineDoc,
)

_DOCUMENTS: dict[str, type[BaseModel]] = {
    "scenario": ScenarioDoc,
    "constellation": ConstellationDoc,
    "timeline": TimelineDoc,
    "requests": RequestsDoc,
    "epoch": EpochDoc,
    "solver": SolverDoc,
    "result": ResultDoc,
}

_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def json_schemas() -> dict[str, dict[str, Any]]:
    """The JSON Schema of each kind of file, keyed by its name (``instance``, ``solver``, ...)."""
    return {name: _schema(model) for name, model in _DOCUMENTS.items()}


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["$schema"] = _DIALECT
    return schema
