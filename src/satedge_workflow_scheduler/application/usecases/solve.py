"""Solve an instance, from Python objects or from files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.files import (
    load_instance,
    load_solver_config,
)
from satedge_workflow_scheduler.application.result import (
    Result,
    SolverConfig,
    save_result,
)
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.rules.feasibility import check
from satedge_workflow_scheduler.solvers.base import Solver
from satedge_workflow_scheduler.solvers.milp.backends.gurobi import GurobiBackend
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.milp.solver import MilpSolver
from satedge_workflow_scheduler.solvers.milp.strategy import BackendFactory
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver

SEQUENTIAL_CONFIG = SequentialConfig()
"""The sequential heuristic with its defaults: the base that the options of a client apply to."""

MILP_CONFIG = MilpConfig(level=Level.PLMM_CAPACITY)
"""The MILP at its highest level: the base that the options of a client apply to."""

DEFAULT_CONFIG = SEQUENTIAL_CONFIG
"""The configuration used when none is given: the sequential heuristic."""

DEFAULT_BACKEND: BackendFactory = GurobiBackend
"""The backend of the MILP when none is given: Gurobi."""


def _sequential(config: SolverConfig, backend: BackendFactory | None) -> Solver:
    assert isinstance(config, SequentialConfig)
    return SequentialSolver(config)


def _milp(config: SolverConfig, backend: BackendFactory | None) -> Solver:
    assert isinstance(config, MilpConfig)
    return MilpSolver(config, backend or DEFAULT_BACKEND)


SOLVER_FACTORIES: dict[
    type[SolverConfig], Callable[[SolverConfig, BackendFactory | None], Solver]
] = {
    SequentialConfig: _sequential,
    MilpConfig: _milp,
}
"""The solver of each kind of configuration: a new method adds its configuration type here."""


@translate_errors
def solve(
    instance: ProblemInstance,
    config: SolverConfig | None = None,
    *,
    backend: BackendFactory | None = None,
) -> Result:
    """Solve ``instance`` with ``config``; by default :data:`DEFAULT_CONFIG`.

    The sequential heuristic runs by default and needs no backend. The MILP runs on Gurobi
    unless ``backend`` gives another backend.

    Raises:
        InvalidInputError: If the configuration is not valid for the instance.
        InfeasibleError: If the solver proves that there is no solution.
        SolverUnavailableError: If Gurobi is not installed or its licence refuses the model.
        SolveFailedError: If the solver stops without a usable solution.
    """
    chosen = DEFAULT_CONFIG if config is None else config
    solver = SOLVER_FACTORIES[type(chosen)](chosen, backend)
    run = solver.run(instance)
    violations = check(instance, run.solution, chosen.deadline)
    return Result(instance, run, chosen.deadline, violations)


@translate_errors
def solve_file(
    instance_path: str | Path,
    *,
    contact_plan: str | Path | None = None,
    online: str | Path | None = None,
    solver: str | Path | None = None,
    output: str | Path | None = None,
    backend: BackendFactory | None = None,
) -> Result:
    """Load an instance and solver configuration from files, solve, and optionally save.

    Raises:
        FileAccessError: If a file cannot be read, or the result cannot be written.
        InvalidInputError: If a file is not valid.
        InfeasibleError, SolverUnavailableError, SolveFailedError: As :func:`solve`.
    """
    instance = load_instance(instance_path, contact_plan=contact_plan, online=online)
    config = None if solver is None else load_solver_config(solver)
    result = solve(instance, config, backend=backend)
    if output is not None:
        save_result(result, output)
    return result
