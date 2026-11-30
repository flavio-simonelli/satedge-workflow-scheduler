"""Use cases: the operations the scheduler offers, built on the domain, the solvers and the files.

This is what other programs use, such as the constellation simulator; the command line in
:mod:`satedge_workflow_scheduler.interface.cli` is a thin layer over it.

- :mod:`.result`: the outcome of a solve, and how to save it.
- :mod:`.solve`: solve an instance, from Python objects or from files.
- :mod:`.compare`: solve one instance with several configurations.
- :mod:`.epoch`: the instance of the next planning epoch.
"""

from satedge_workflow_scheduler.application.compare import compare
from satedge_workflow_scheduler.application.epoch import next_epoch
from satedge_workflow_scheduler.application.result import (
    Result,
    SolverConfig,
    save_result,
)
from satedge_workflow_scheduler.application.solve import (
    DEFAULT_CONFIG,
    solve,
    solve_file,
)

__all__ = [
    "DEFAULT_CONFIG",
    "Result",
    "SolverConfig",
    "compare",
    "next_epoch",
    "save_result",
    "solve",
    "solve_file",
]
