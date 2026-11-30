"""Errors of the input and output files.

Every error that leaves :mod:`satedge_workflow_scheduler.io` is a :class:`DocumentError`: the
errors of the domain met while translating a file are wrapped in it, with the name of the file.
"""

from __future__ import annotations

from satedge_workflow_scheduler.common.errors import SchedulerError


class DocumentError(SchedulerError):
    """A file does not describe valid data: it is not valid YAML or JSON, it does not match its
    format, or it describes data that the domain rejects.

    The message names the file and, where possible, the field that is wrong.
    """


class DocumentAccessError(DocumentError):
    """A file cannot be read or written: it does not exist, or the permissions forbid it."""
