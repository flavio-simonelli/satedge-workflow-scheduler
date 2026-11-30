"""Entry point of the command line: builds the parser from the commands and runs the chosen one."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

from satedge_workflow_scheduler.application import ApplicationError
from satedge_workflow_scheduler.interface.cli import output
from satedge_workflow_scheduler.interface.cli.commands import COMMANDS
from satedge_workflow_scheduler.interface.cli.errors import CliError

_PROGRAM = "satedge-workflow-scheduler"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit code.

    An expected error, of the scheduler or of the command line, is printed as one message and
    gives exit code 1. Any other exception is a bug and is not caught, so that its traceback is
    shown.
    """
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (ApplicationError, CliError) as error:
        print(output.error(error), file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """The parser of the command line, with one sub-command per module of ``commands``."""
    parser = argparse.ArgumentParser(
        prog=_PROGRAM,
        description="Pianificazione delle pipeline sulla costellazione.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMANDO")
    for register in COMMANDS:
        register(subparsers)
    return parser


def _version() -> str:
    try:
        return version(_PROGRAM)
    except PackageNotFoundError:
        return "0+unknown"
