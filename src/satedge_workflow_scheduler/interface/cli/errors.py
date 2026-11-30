"""Errors of the command line."""

from satedge_workflow_scheduler.common.errors import SchedulerError


class UsageError(SchedulerError):
    """The options given to a command do not fit together."""
