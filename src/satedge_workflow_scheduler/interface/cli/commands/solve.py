"""``solve``: solve an instance, print a summary, and optionally save the result.

The solver comes from the solver file, if given; the options on the line override its fields.
"""

import argparse
import sys
from pathlib import Path

from satedge_workflow_scheduler import application
from satedge_workflow_scheduler.interface.cli import output
from satedge_workflow_scheduler.interface.cli.options import (
    Subparsers,
    add_instance_arguments,
    load_instance_from,
)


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
        "--method", choices=application.METHODS, help="metodo di soluzione"
    )
    solver.add_argument(
        "--deadline", choices=application.DEADLINES, help="modalità delle scadenze"
    )

    milp = parser.add_argument_group("MILP", "valgono solo con il metodo milp")
    milp.add_argument("--level", type=int, choices=application.LEVELS, help="livello")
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
    config = application.configure_solver(args.solver, _options(args))
    result = application.solve(instance, config)
    if args.output is not None:
        application.save_result(result, args.output)
    summary = application.summarize(result)
    if not args.quiet:
        print(output.summary(summary))
    if args.check and summary.violations:
        print(output.violations(summary.violations), file=sys.stderr)
        return 1
    return 0


def _options(args: argparse.Namespace) -> application.SolverOptions:
    return application.SolverOptions(
        method=args.method,
        deadline=args.deadline,
        level=args.level,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        verbose=args.verbose,
    )
