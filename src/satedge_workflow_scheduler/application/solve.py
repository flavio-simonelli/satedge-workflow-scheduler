"""Solve an instance, from Python objects or from files."""

from __future__ import annotations

from pathlib import Path

from satedge_workflow_scheduler.analysis import analyze
from satedge_workflow_scheduler.application.result import (
    Result,
    SolverConfig,
    save_result,
)
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.io.files import load_instance, load_solver_config
from satedge_workflow_scheduler.solvers.milp.backends.gurobi import GurobiBackend
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.milp.solver import MilpSolver
from satedge_workflow_scheduler.solvers.milp.strategy import BackendFactory
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver

DEFAULT_CONFIG = MilpConfig(level=Level.PLMM_CAPACITY)
"""The configuration used when none is given: the MILP at its highest level."""


def solve(
    instance: ProblemInstance,
    config: SolverConfig | None = None,
    *,
    backend: BackendFactory | None = None,
) -> Result:
    """Solve ``instance`` with ``config``; by default :data:`DEFAULT_CONFIG`.

    The MILP runs on Gurobi unless ``backend`` gives another backend; the sequential heuristic
    needs none.

    Raises:
        SolverError: If the solver fails, stops without a solution, or Gurobi is not installed.
        InfeasibleModelError: If the solver proves that there is no solution.
    """
    chosen = DEFAULT_CONFIG if config is None else config
    if isinstance(chosen, SequentialConfig):
        run = SequentialSolver(chosen).run(instance)
    else:
        run = MilpSolver(chosen, backend or GurobiBackend).run(instance)
    metrics = analyze(instance, run.solution, chosen.deadline)
    return Result(instance, run, metrics, chosen.deadline)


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
        DocumentError: If one of the files cannot be read or is not valid.
        SolverError: As :func:`solve`.
    """
    instance = load_instance(instance_path, contact_plan=contact_plan, online=online)
    config = None if solver is None else load_solver_config(solver)
    result = solve(instance, config, backend=backend)
    if output is not None:
        save_result(result, output)
    return result
