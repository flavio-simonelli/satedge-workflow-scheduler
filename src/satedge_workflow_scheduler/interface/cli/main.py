"""Entry point of the command line: builds the parser from the commands and runs the chosen one."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

from satedge_workflow_scheduler.common.errors import SchedulerError
from satedge_workflow_scheduler.interface.cli.commands import COMMANDS

_PROGRAM = "satedge-workflow-scheduler"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except SchedulerError as error:
        print(f"errore: {error}", file=sys.stderr)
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
