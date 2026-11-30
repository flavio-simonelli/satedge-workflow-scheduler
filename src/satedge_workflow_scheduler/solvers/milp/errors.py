"""Errors of the MILP solver.

:class:`ModelBuildError` derives from :class:`SchedulerError` directly, not from
:class:`SolverError`: it reports a fault of the model being built (a block that declared
something inconsistent), that is a bug, not a failure of the solve.
"""

from __future__ import annotations

from satedge_workflow_scheduler.common.errors import SchedulerError
from satedge_workflow_scheduler.solvers.errors import SolverConfigError


class ModelBuildError(SchedulerError):
    """The model cannot be built: a declaration is inconsistent with the rest of the model."""


class MilpConfigError(SolverConfigError):
    """A configuration of the MILP asks for something that is not a valid model."""
