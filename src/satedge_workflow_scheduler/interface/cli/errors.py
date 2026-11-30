"""Errors of the command line itself.

The errors of the scheduler reach the command line as
:class:`~satedge_workflow_scheduler.application.errors.ApplicationError`; these are the ones the
command line raises on its own, about its options and the files it writes.
"""


class CliError(Exception):
    """Base class of the errors of the command line."""


class UsageError(CliError):
    """The options given to a command do not fit together."""


class OutputFileError(CliError):
    """A file the command was asked to write cannot be written."""
