"""``schema``: write the JSON Schema of each kind of file the program reads or writes.

A JSON Schema describes the fields of a document: editors use it to validate a file and to
suggest its fields while it is written. The program itself does not read these files.
"""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from satedge_workflow_scheduler.interface.cli.options import Subparsers
from satedge_workflow_scheduler.io.documents import (
    ContactPlanDoc,
    InstanceDoc,
    OnlineDoc,
    ResultDoc,
    SolverDoc,
)

SCHEMAS: dict[str, type[BaseModel]] = {
    "instance": InstanceDoc,
    "contact_plan": ContactPlanDoc,
    "online": OnlineDoc,
    "solver": SolverDoc,
    "result": ResultDoc,
}
"""The documents whose schema is written, by file name."""

_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def register(subparsers: Subparsers) -> None:
    parser = subparsers.add_parser("schema", help="scrive i JSON Schema dei file")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("schemas"),
        help="cartella di destinazione",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    directory: Path = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in SCHEMAS.items():
        file = directory / f"{name}.schema.json"
        file.write_text(_schema_text(model), encoding="utf-8")
        print(file)
    return 0


def _schema_text(model: type[BaseModel]) -> str:
    schema = model.model_json_schema()
    schema["$schema"] = _DIALECT
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
