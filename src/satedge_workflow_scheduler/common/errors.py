"""Exception base of the package, and the errors of the shared value objects.

How errors are organised, from the innermost layer to the client:

- Every error derives from :class:`SchedulerError`.
- Each package declares its errors in its own ``errors`` module, with one base class for the
  package when it has several kinds of error (for example ``SolverError`` in
  :mod:`satedge_workflow_scheduler.solvers.errors`).
- A layer raises its own errors. When it calls a layer below, it lets that layer's errors pass
  only if they still make sense to its own callers; otherwise it translates them at its
  boundary with ``raise TheirOwnError(...) from error``, which keeps the original as the cause.
- The application layer (:mod:`satedge_workflow_scheduler.application.errors`) is the last
  boundary: a client receives only its errors, whatever layer they started in.
- A bug is not translated: a broken invariant of the code raises ``TypeError``,
  ``AssertionError`` or a ``SchedulerError`` that the application reports as internal.
"""

from __future__ import annotations


class SchedulerError(Exception):
    """Base class for all exceptions raised by the package."""


class TimeWindowError(SchedulerError, ValueError):
    """A time window, or a set of windows, is not valid: not finite, negative, empty, or
    overlapping.

    It is also a ``ValueError``, so that validators that expect one (such as pydantic's) report
    it as an invalid value.
    """
