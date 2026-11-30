"""``solve``: solve an instance, print a summary, and optionally save the result.

The solver comes from the solver file, if given; the options on the line override its fields.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

from satedge_workflow_scheduler import application
from satedge_workflow_scheduler.interface.cli import output
from satedge_workflow_scheduler.interface.cli.errors import UsageError
from satedge_workflow_scheduler.interface.cli.options import (
    Subparsers,
    add_instance_arguments,
    load_instance_from,
)
from satedge_workflow_scheduler.io.files import load_solver_config
from satedge_workflow_scheduler.scheduling.deadline import DeadlineMode
from satedge_workflow_scheduler.solvers.milp.backends.ports import SolveParams
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig

_MILP = "milp"
_SEQUENTIAL = "sequential"


def register(subparsers: Subparsers) -> None:
    parser = subparsers.add_parser("solve", help="risolve un'istanza")
    add_instance_arguments(parser)
    parser.add_argument("-s", "--solver", type=Path, help="file YAML del solver")
    parser.add_argument(
        "-o", "--output", type=Path, help="file JSON in cui salvare il risultato"
    )
    parser.add_argument(
        "--check", action="store_true", help="esce con 1 se ci sono violazioni"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="non stampa il riepilogo"
    )

    solver = parser.add_argument_group("solutore", "sovrascrivono il file del solutore")
    solver.add_argument(
        "--method", choices=[_MILP, _SEQUENTIAL], help="metodo di soluzione"
    )
    solver.add_argument(
        "--deadline",
        choices=[mode.value for mode in DeadlineMode],
        help="modalità delle scadenze",
    )

    milp = parser.add_argument_group("MILP", "valgono solo con il metodo milp")
    milp.add_argument(
        "--level", type=int, choices=[int(level) for level in Level], help="livello"
    )
    milp.add_argument(
        "--time-limit", type=float, metavar="S", help="limite di tempo in secondi"
    )
    milp.add_argument("--mip-gap", type=float, help="gap relativo")
    milp.add_argument("--threads", type=int, help="numero di thread")
    milp.add_argument(
        "-v", "--verbose", action="store_true", help="mostra il log del solver"
    )

    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    instance = load_instance_from(args)
    result = application.solve(instance, solver_config(args))
    if args.output is not None:
        application.save_result(result, args.output)
    if not args.quiet:
        print(output.summary(result))
    found = result.metrics.violations
    if args.check and found:
        print(output.violations(found), file=sys.stderr)
        return 1
    return 0


# --- Solver configuration: the solver file, with the options on the line ------------------


def solver_config(args: argparse.Namespace) -> application.SolverConfig | None:
    """The configuration to solve with; ``None`` lets :func:`application.solve` use its default.

    The method is the one on the line, else the one of the solver file. With neither, any
    option on the line makes it the MILP with its default level.

    Raises:
        UsageError: If MILP options are given for the sequential method.
    """
    base = None if args.solver is None else load_solver_config(args.solver)
    method = args.method or _method_of(base)
    if method is None:
        return _milp(args, None) if _any_option_given(args) else None
    if method == _SEQUENTIAL:
        return _sequential(args, base)
    return _milp(args, base)


def _method_of(config: application.SolverConfig | None) -> str | None:
    if config is None:
        return None
    return _SEQUENTIAL if isinstance(config, SequentialConfig) else _MILP


def _sequential(
    args: argparse.Namespace, base: application.SolverConfig | None
) -> SequentialConfig:
    if _milp_option_given(args):
        raise UsageError(
            "--level, --time-limit, --mip-gap, --threads e -v valgono solo per il MILP"
        )
    config = base if isinstance(base, SequentialConfig) else SequentialConfig()
    return _with_deadline(config, args.deadline)


def _milp(
    args: argparse.Namespace, base: application.SolverConfig | None
) -> MilpConfig:
    config = base if isinstance(base, MilpConfig) else application.DEFAULT_CONFIG
    if args.level is not None:
        config = dataclasses.replace(config, level=Level(args.level))
    config = _with_deadline(config, args.deadline)
    return dataclasses.replace(config, solve=_with_solve_params(config.solve, args))


def _with_deadline[C: (MilpConfig, SequentialConfig)](
    config: C, deadline: str | None
) -> C:
    if deadline is None:
        return config
    return dataclasses.replace(config, deadline=DeadlineMode(deadline))


def _with_solve_params(params: SolveParams, args: argparse.Namespace) -> SolveParams:
    """The parameters of the MILP run, with those given on the line."""
    return dataclasses.replace(
        params,
        time_limit=_given_or(args.time_limit, params.time_limit),
        mip_gap=_given_or(args.mip_gap, params.mip_gap),
        threads=_given_or(args.threads, params.threads),
        verbose=params.verbose or args.verbose,
    )


def _given_or[T](given: T | None, default: T) -> T:
    return default if given is None else given


def _any_option_given(args: argparse.Namespace) -> bool:
    return _milp_option_given(args) or args.deadline is not None


def _milp_option_given(args: argparse.Namespace) -> bool:
    return bool(
        args.level is not None
        or args.time_limit is not None
        or args.mip_gap is not None
        or args.threads is not None
        or args.verbose
    )
