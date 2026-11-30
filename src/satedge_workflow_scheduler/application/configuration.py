"""The solver configuration of a solve: a solver file, with the options a client overrides.

A client (such as the command line) passes plain values in :class:`SolverOptions`, and does not
need to know how the configurations of the solvers are built.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.files import load_solver_config
from satedge_workflow_scheduler.application.result import SolverConfig
from satedge_workflow_scheduler.application.usecases.solve import (
    MILP_CONFIG,
    SEQUENTIAL_CONFIG,
)
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.solvers.errors import SolverConfigError
from satedge_workflow_scheduler.solvers.milp.backends.ports import SolveParams
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig

MILP = "milp"
SEQUENTIAL = "sequential"

METHODS: tuple[str, ...] = (MILP, SEQUENTIAL)
"""The solution methods a client can choose."""

DEADLINES: tuple[str, ...] = tuple(mode.value for mode in DeadlineMode)
"""The deadline modes a client can choose."""

LEVELS: tuple[int, ...] = tuple(int(level) for level in Level)
"""The levels of the MILP a client can choose."""

VERBOSE: bool = False
"""Whether the solver writes its log when the client does not ask for it."""


@dataclass(frozen=True)
class SolverOptions:
    """The options a client overrides in the solver configuration; ``None`` means not given.

    Attributes:
        method: One of :data:`METHODS`.
        deadline: One of :data:`DEADLINES`.
        level: Level of the MILP, one of :data:`LEVELS`.
        time_limit: Time limit of the MILP, in seconds.
        mip_gap: Relative gap at which the MILP stops.
        threads: Threads of the MILP.
        verbose: Whether the MILP shows the log of the solver.
    """

    method: str | None = None
    deadline: str | None = None
    level: int | None = None
    time_limit: float | None = None
    mip_gap: float | None = None
    threads: int | None = None
    verbose: bool = VERBOSE

    @property
    def milp_given(self) -> bool:
        """Whether an option that applies only to the MILP is given."""
        return (
            self.level is not None
            or self.time_limit is not None
            or self.mip_gap is not None
            or self.threads is not None
            or self.verbose
        )

    @property
    def any_given(self) -> bool:
        """Whether any option is given."""
        return self.method is not None or self.deadline is not None or self.milp_given


@translate_errors
def configure_solver(
    solver_file: str | Path | None = None, options: SolverOptions | None = None
) -> SolverConfig | None:
    """The configuration of the solver file, if given, with ``options`` applied over it.

    The method is the one of the options, else the one of the file. With neither, the options
    of the MILP make it the MILP (from :data:`MILP_CONFIG`), the other options make it the
    sequential method, and no option at all gives ``None``, which lets :func:`solve` use
    :data:`DEFAULT_CONFIG`.

    Raises:
        FileAccessError: If the solver file cannot be read.
        InvalidInputError: If the file is not valid, an option has a value out of its choices,
            or options of the MILP are given for the sequential method.
    """
    given = options or SolverOptions()
    base = None if solver_file is None else load_solver_config(solver_file)
    method = given.method or _method_of(base)
    if method is None:
        if given.milp_given:
            return _milp(given, None)
        return _sequential(given, None) if given.any_given else None
    if method == SEQUENTIAL:
        return _sequential(given, base)
    if method == MILP:
        return _milp(given, base)
    raise SolverConfigError(
        f"method must be one of {', '.join(METHODS)}, got {method!r}"
    )


def _method_of(config: SolverConfig | None) -> str | None:
    if config is None:
        return None
    return SEQUENTIAL if isinstance(config, SequentialConfig) else MILP


def _sequential(options: SolverOptions, base: SolverConfig | None) -> SequentialConfig:
    if options.milp_given:
        raise SolverConfigError(
            "level, time limit, MIP gap, threads and verbose apply only to the MILP, "
            "not to the sequential method"
        )
    config = base if isinstance(base, SequentialConfig) else SEQUENTIAL_CONFIG
    return _with_deadline(config, options.deadline)


def _milp(options: SolverOptions, base: SolverConfig | None) -> MilpConfig:
    config = base if isinstance(base, MilpConfig) else MILP_CONFIG
    if options.level is not None:
        config = dataclasses.replace(config, level=_level(options.level))
    config = _with_deadline(config, options.deadline)
    return dataclasses.replace(config, solve=_with_solve_params(config.solve, options))


def _level(value: int) -> Level:
    try:
        return Level(value)
    except ValueError as error:
        choices = ", ".join(str(level) for level in LEVELS)
        raise SolverConfigError(
            f"level must be one of {choices}, got {value}"
        ) from error


def _with_deadline[C: (MilpConfig, SequentialConfig)](
    config: C, deadline: str | None
) -> C:
    if deadline is None:
        return config
    try:
        mode = DeadlineMode(deadline)
    except ValueError as error:
        choices = ", ".join(DEADLINES)
        raise SolverConfigError(
            f"deadline must be one of {choices}, got {deadline!r}"
        ) from error
    return dataclasses.replace(config, deadline=mode)


def _with_solve_params(params: SolveParams, options: SolverOptions) -> SolveParams:
    return dataclasses.replace(
        params,
        time_limit=_given_or(options.time_limit, params.time_limit),
        mip_gap=_given_or(options.mip_gap, params.mip_gap),
        threads=_given_or(options.threads, params.threads),
        verbose=params.verbose or options.verbose,
    )


def _given_or[T](given: T | None, default: T) -> T:
    return default if given is None else given
