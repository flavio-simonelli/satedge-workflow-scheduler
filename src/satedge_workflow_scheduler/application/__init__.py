"""Use cases: the operations the scheduler offers, built on the domain, the solvers and the files.

This is what other programs use, such as the constellation simulator; the command line in
:mod:`satedge_workflow_scheduler.interface.cli` is a thin layer over it. Every use case raises
only the errors of :mod:`.errors`.

- :mod:`.result`: the outcome of a solve, and how to save it.
- :mod:`.solve`: solve an instance, from Python objects or from files.
- :mod:`.compare`: solve one instance with several configurations.
- :mod:`.epoch`: the instance of the next planning epoch.
- :mod:`.check`: check a stored result against its instance.
- :mod:`.configuration`: the solver configuration, from a file and the options of a client.
- :mod:`.summary`: the figures of a solve, ready to be shown.
- :mod:`.files`: read and write instances, epoch states, solver configurations and results.
- :mod:`.schemas`: the JSON Schema of each kind of file.
- :mod:`.errors`: the errors a client receives.
"""

from satedge_workflow_scheduler.application.check import check_result
from satedge_workflow_scheduler.application.compare import compare
from satedge_workflow_scheduler.application.configuration import (
    DEADLINES,
    LEVELS,
    METHODS,
    SolverOptions,
    configure_solver,
)
from satedge_workflow_scheduler.application.epoch import next_epoch
from satedge_workflow_scheduler.application.errors import (
    ApplicationError,
    FileAccessError,
    InfeasibleError,
    InternalError,
    InvalidInputError,
    SolveFailedError,
    SolverUnavailableError,
)
from satedge_workflow_scheduler.application.files import (
    load_instance,
    load_online_state,
    load_solver_config,
    read_result,
    write_instance,
    write_online_state,
)
from satedge_workflow_scheduler.application.result import (
    Result,
    SolverConfig,
    save_result,
)
from satedge_workflow_scheduler.application.schemas import json_schemas
from satedge_workflow_scheduler.application.solve import (
    DEFAULT_CONFIG,
    solve,
    solve_file,
)
from satedge_workflow_scheduler.application.summary import Summary, summarize
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.scheduling.feasibility import Violation

__all__ = [
    "DEADLINES",
    "DEFAULT_CONFIG",
    "LEVELS",
    "METHODS",
    "ApplicationError",
    "FileAccessError",
    "InfeasibleError",
    "InternalError",
    "InvalidInputError",
    "ProblemInstance",
    "Result",
    "SolveFailedError",
    "SolverConfig",
    "SolverOptions",
    "SolverUnavailableError",
    "Summary",
    "Violation",
    "check_result",
    "compare",
    "configure_solver",
    "json_schemas",
    "load_instance",
    "load_online_state",
    "load_solver_config",
    "next_epoch",
    "read_result",
    "save_result",
    "solve",
    "solve_file",
    "summarize",
    "write_instance",
    "write_online_state",
]
