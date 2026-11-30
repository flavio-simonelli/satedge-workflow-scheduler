"""``compare``: solve one instance with several solver files and compare the outcomes."""

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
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

type Row = dict[str, object]


def register(subparsers: Subparsers) -> None:
    parser = subparsers.add_parser(
        "compare", help="confronta più solutori sulla stessa istanza"
    )
    add_instance_arguments(parser)
    parser.add_argument(
        "solvers", type=Path, nargs="+", metavar="SOLVER", help="file YAML dei solutori"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="file .csv o .json con il confronto"
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    instance = load_instance_from(args)
    results = application.compare(instance, _load_solvers(args.solvers))
    rows = [_row(label, result) for label, result in results.items()]
    print(output.table(rows))
    if args.output is not None:
        _write(args.output, rows)
    return 1 if any(row["violazioni"] for row in rows) else 0


def _load_solvers(paths: Sequence[Path]) -> dict[str, application.SolverConfig]:
    """Each solver file, labelled by its name without extension."""
    configs: dict[str, application.SolverConfig] = {}
    for path in paths:
        label = path.stem
        if label in configs:
            raise UsageError(f"due solutori hanno lo stesso nome: {label}")
        configs[label] = load_solver_config(path)
    return configs


def _row(label: str, result: application.Result) -> Row:
    """The figures of one solver, as a row of the comparison."""
    metrics = result.metrics
    solution = result.solution
    stats = result.statistics
    objective = solution.objective.primary if solution.objective else None
    return {
        "solutore": label,
        "metodo": stats.method,
        "stato": solution.status.value,
        "accettate": len(metrics.accepted_ids),
        "rifiutate": len(metrics.requests) - len(metrics.accepted_ids),
        "ritardo_totale_s": round(metrics.total_tardiness, 3),
        "risposta_media_s": _round(metrics.mean_response),
        "obiettivo": _round(objective),
        "tempo_solver_s": _round(stats.solver_time_s),
        "tempo_totale_s": _round(stats.wall_time_s),
        "gap": _round(stats.gap),
        "violazioni": len(metrics.violations),
    }


def _write(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write the rows as CSV, or as JSON if the file name does not end in ``.csv``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
    else:
        text = json.dumps(list(rows), indent=2, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8")


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)
