"""Solve one instance with several configurations, to compare them."""

from __future__ import annotations

from collections.abc import Mapping

from satedge_workflow_scheduler.application.result import Result, SolverConfig
from satedge_workflow_scheduler.application.solve import solve
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.solvers.milp.strategy import BackendFactory


def compare(
    instance: ProblemInstance,
    configs: Mapping[str, SolverConfig],
    *,
    backend: BackendFactory | None = None,
) -> dict[str, Result]:
    """Solve ``instance`` once per configuration, keyed by the label of the configuration."""
    return {
        label: solve(instance, config, backend=backend)
        for label, config in configs.items()
    }
