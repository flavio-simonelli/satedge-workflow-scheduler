"""The arguments shared by several commands, and what they load."""

import argparse
from pathlib import Path

from satedge_workflow_scheduler import application

type Subparsers = argparse._SubParsersAction[argparse.ArgumentParser]
"""Where each command adds its own parser."""


def add_instance_arguments(parser: argparse.ArgumentParser) -> None:
    """The scenario file, which names the files of the instance."""
    parser.add_argument(
        "scenario", type=Path, help="file dello scenario, che indica gli altri file"
    )


def load_instance_from(args: argparse.Namespace) -> application.ProblemInstance:
    """The instance named by the arguments of :func:`add_instance_arguments`."""
    return application.load_instance(args.scenario)
