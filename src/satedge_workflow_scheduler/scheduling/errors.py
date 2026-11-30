"""Errors of the scheduling rules, shared by the solvers.

The solvers translate them into their own errors, because the same fact (a calendar with no
delivery) means a failure of the solver for a solution, and a fault of the input for a committed
calendar. One that reaches the application untranslated is reported as internal.
"""

from __future__ import annotations

from satedge_workflow_scheduler.common.errors import SchedulerError


class SchedulingError(SchedulerError):
    """Base class of the errors of the scheduling rules."""


class DeliveryError(SchedulingError):
    """The calendar delivers no final output of the request to the ground station."""
