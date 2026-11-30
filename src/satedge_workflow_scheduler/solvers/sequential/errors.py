"""Errors of the sequential heuristics."""

from __future__ import annotations

from satedge_workflow_scheduler.domain.errors import InstanceError
from satedge_workflow_scheduler.solvers.errors import SolverConfigError


class SequentialConfigError(SolverConfigError):
    """A configuration of the sequential heuristic is not valid."""


class CommittedCalendarError(InstanceError):
    """The committed calendar of an instance does not deliver a committed request.

    Unlike a failure of the solver, this is a fault of the input: the committed calendar comes from
    a previous plan and must already be consistent with the instance.
    """
