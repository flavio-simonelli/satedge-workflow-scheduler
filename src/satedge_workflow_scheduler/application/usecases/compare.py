"""Solve one instance with several configurations, to compare them."""

from __future__ import annotations

from collections.abc import Mapping

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.result import Result, SolverConfig
from satedge_workflow_scheduler.application.usecases.solve import solve
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.solvers.milp.strategy import BackendFactory


@translate_errors
def compare(
    instance: ProblemInstance,
    configs: Mapping[str, SolverConfig],
    *,
    backend: BackendFactory | None = None,
) -> dict[str, Result]:
    """Solve ``instance`` once per configuration, keyed by the label of the configuration.

    Raises:
        ApplicationError: As :func:`solve`, for the first configuration that fails.
    """
    return {
        label: solve(instance, config, backend=backend)
        for label, config in configs.items()
    }
