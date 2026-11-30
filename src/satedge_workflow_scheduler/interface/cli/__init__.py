"""Command line: solve an instance, check a result, compare solvers, write schemas.

Layout:

- :mod:`.main`: the entry point; builds the parser from the commands and runs the chosen one.
- :mod:`.commands`: one module per command, with its options (``register``) and its
  execution (``run``) side by side.
- :mod:`.options`: the arguments shared by several commands.
- :mod:`.output`: the text the commands print.

Exit codes: 0 on success; 1 when the data is invalid, a solve fails, or a check finds violations;
2 when the arguments are wrong (reported by argparse).
"""

from satedge_workflow_scheduler.interface.cli.errors import UsageError
from satedge_workflow_scheduler.interface.cli.main import build_parser, main

__all__ = ["UsageError", "build_parser", "main"]
