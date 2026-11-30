"""The commands of the command line, one module each.

Every module has the same two functions:

- ``register(subparsers)`` adds the command, its options, and its handler;
- ``run(args)`` executes the command and returns the exit code.
"""

from collections.abc import Callable

from satedge_workflow_scheduler.interface.cli.commands import (
    check,
    compare,
    schema,
    solve,
)
from satedge_workflow_scheduler.interface.cli.options import Subparsers

COMMANDS: tuple[Callable[[Subparsers], None], ...] = (
    solve.register,
    check.register,
    compare.register,
    schema.register,
)
"""The commands, in the order the help lists them."""
