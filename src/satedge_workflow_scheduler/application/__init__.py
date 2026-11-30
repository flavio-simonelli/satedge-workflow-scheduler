"""The application layer: the use cases of the scheduler, and the support they need.

This is what other programs use, such as the constellation simulator; the command line in
:mod:`satedge_workflow_scheduler.interface.cli` is a thin layer over it. Every use case raises
only the errors of :mod:`.errors`.

- :mod:`.usecases`: the use cases, one module each (solve, compare, check).
- :mod:`.result`: the outcome of a solve, and how to save it.
- :mod:`.configuration`: the solver configuration, from a file and the options of a client.
- :mod:`.summary`: the figures of a solve, ready to be shown.
- :mod:`.files`: read and write instances, epoch states, solver configurations and results.
- :mod:`.mapping`: translate the documents of the files into the domain, and back.
- :mod:`.schemas`: the JSON Schema of each kind of file.
- :mod:`.errors`: the errors a client receives.
"""

from satedge_workflow_scheduler.application.configuration import (
    DEADLINES,
    LEVELS,
    METHODS,
    SolverOptions,
    configure_solver,
)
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
from satedge_workflow_scheduler.application.summary import Summary, summarize
from satedge_workflow_scheduler.application.usecases.check import check_result
from satedge_workflow_scheduler.application.usecases.compare import compare
from satedge_workflow_scheduler.application.usecases.solve import (
    DEFAULT_CONFIG,
    solve,
    solve_file,
)
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.rules.feasibility import Violation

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
    "read_result",
    "save_result",
    "solve",
    "solve_file",
    "summarize",
    "write_instance",
    "write_online_state",
]
