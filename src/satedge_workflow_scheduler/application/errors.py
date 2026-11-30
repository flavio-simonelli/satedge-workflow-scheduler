"""The errors a client of the scheduler receives, and their translation from the layers below.

This is the last boundary of the package: every use case is decorated with
:func:`translate_errors`, so a client sees only the classes below, whatever layer the error
started in. The original error stays reachable as ``__cause__``.

Each class says what went wrong from the point of view of the client, so that it can decide
what to do:

- :class:`FileAccessError`: a file is missing or cannot be written; check the path.
- :class:`InvalidInputError`: the data or the configuration are not valid; fix them.
- :class:`InfeasibleError`: the instance has no solution; relax it.
- :class:`SolverUnavailableError`: the solver cannot run here; install it or change licence.
- :class:`SolveFailedError`: the solver ran but found no usable solution; try other limits.
- :class:`InternalError`: a bug of the scheduler; report it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping

from satedge_workflow_scheduler.common.errors import SchedulerError, TimeWindowError
from satedge_workflow_scheduler.domain.errors import InstanceError
from satedge_workflow_scheduler.io.errors import DocumentAccessError, DocumentError
from satedge_workflow_scheduler.solvers.errors import (
    BackendError,
    InfeasibleModelError,
    SolverConfigError,
    SolverError,
)


class ApplicationError(SchedulerError):
    """Base class of the errors a client of the scheduler receives."""


class FileAccessError(ApplicationError):
    """A file cannot be read or written: it does not exist, or the permissions forbid it."""


class InvalidInputError(ApplicationError):
    """The input is not valid: a file that does not match its format, an instance that violates
    a condition of the model, or an invalid solver configuration."""


class InfeasibleError(ApplicationError):
    """The solver proved that the instance has no solution.

    Attributes:
        reasons: Reason of the infeasibility for each request that causes it, keyed by
            request identifier. Empty when the reasons are not known.
    """

    def __init__(self, message: str, reasons: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.reasons: dict[str, str] = dict(reasons or {})


class SolverUnavailableError(ApplicationError):
    """The solver cannot run here: it is not installed, it has no valid licence, or the licence
    does not allow a model of this size."""


class SolveFailedError(ApplicationError):
    """The solver ran but stopped without a usable solution, for example at its time limit."""


class InternalError(ApplicationError):
    """A bug of the scheduler: an invariant of the code does not hold."""


def translate_errors[**P, R](use_case: Callable[P, R]) -> Callable[P, R]:
    """Decorate a use case so that it raises only :class:`ApplicationError`.

    An error of the package is translated by :func:`application_error`, keeping it as the
    cause; any other exception is not an expected failure and passes unchanged.
    """

    @functools.wraps(use_case)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return use_case(*args, **kwargs)
        except ApplicationError:
            raise
        except SchedulerError as error:
            raise application_error(error) from error

    return wrapper


def application_error(error: SchedulerError) -> ApplicationError:
    """The error a client receives for ``error``, raised by a layer below the application."""
    message = str(error)
    match error:
        case DocumentAccessError():
            return FileAccessError(message)
        case (
            DocumentError() | InstanceError() | SolverConfigError() | TimeWindowError()
        ):
            return InvalidInputError(message)
        case InfeasibleModelError():
            return InfeasibleError(message, error.reasons)
        case BackendError():
            return SolverUnavailableError(message)
        case SolverError():
            return SolveFailedError(message)
        case _:
            return InternalError(f"{type(error).__name__}: {message}")
