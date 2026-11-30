"""``check``: verify a result file against its instance."""

import argparse
import sys
from pathlib import Path

from satedge_workflow_scheduler import application
from satedge_workflow_scheduler.interface.cli import output
from satedge_workflow_scheduler.interface.cli.options import (
    Subparsers,
    add_instance_arguments,
    load_instance_from,
)


def register(subparsers: Subparsers) -> None:
    parser = subparsers.add_parser("check", help="verifica un risultato sull'istanza")
    add_instance_arguments(parser)
    parser.add_argument("result", type=Path, help="file JSON del risultato")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    instance = load_instance_from(args)
    found = application.check_result(instance, args.result)
    if found:
        print(output.violations(found), file=sys.stderr)
        return 1
    print("risultato valido")
    return 0
