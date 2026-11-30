"""Errors of the solvers, shared by the heuristic and the MILP.

Two families, because they have different causes and different remedies:

- :class:`SolverConfigError`: the configuration asks for something invalid; the user must fix it.
- :class:`SolverError`: the configuration is valid, but the solve did not produce a solution.
"""

from __future__ import annotations

from collections.abc import Mapping

from satedge_workflow_scheduler.common.errors import SchedulerError


class SolverConfigError(SchedulerError):
    """A configuration of a solver is not valid."""


class SolverError(SchedulerError):
    """The solve failed: the optimizer stopped without a usable solution, or returned one that
    cannot be decoded."""


class InfeasibleModelError(SolverError):
    """The solver proved that the instance has no solution.

    Attributes:
        reasons: Reason of the infeasibility for each request that causes it, keyed by
            request identifier. Empty when the reasons are not known.
    """

    def __init__(self, message: str, reasons: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.reasons: dict[str, str] = dict(reasons or {})


class BackendError(SolverError):
    """The optimization backend cannot run here: it is not installed, it has no valid licence,
    or the licence does not allow a model of this size."""
