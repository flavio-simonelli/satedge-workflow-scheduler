"""``schema``: write the JSON Schema of each kind of file the program reads or writes.

A JSON Schema describes the fields of a document: editors use it to validate a file and to
suggest its fields while it is written. The program itself does not read these files.
"""

import argparse
import json
from pathlib import Path

from satedge_workflow_scheduler import application
from satedge_workflow_scheduler.interface.cli import output
from satedge_workflow_scheduler.interface.cli.options import Subparsers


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
    for name, schema in application.json_schemas().items():
        file = directory / f"{name}.schema.json"
        output.write_file(file, json.dumps(schema, indent=2, ensure_ascii=False) + "\n")
        print(file)
    return 0
