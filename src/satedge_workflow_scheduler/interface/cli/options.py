"""The arguments shared by several commands, and what they load."""

import argparse
from pathlib import Path

from satedge_workflow_scheduler import application
from satedge_workflow_scheduler.domain.instance import ProblemInstance

type Subparsers = argparse._SubParsersAction[argparse.ArgumentParser]
"""Where each command adds its own parser."""


def add_instance_arguments(parser: argparse.ArgumentParser) -> None:
    """The instance file, and the optional files that complete it."""
    parser.add_argument("instance", type=Path, help="file YAML dell'istanza")
    parser.add_argument(
        "-c", "--contact-plan", type=Path, help="file YAML del contact plan"
    )
    parser.add_argument("--online", type=Path, help="file YAML dello stato online")


def load_instance_from(args: argparse.Namespace) -> ProblemInstance:
    """The instance named by the arguments of :func:`add_instance_arguments`."""
    return application.load_instance(
        args.instance, contact_plan=args.contact_plan, online=args.online
    )
