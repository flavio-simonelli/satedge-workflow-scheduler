"""The text the commands print: the summary of a solve, the violations, and tables."""

from collections.abc import Mapping, Sequence

from satedge_workflow_scheduler.domain.requests import Priority
from satedge_workflow_scheduler.domain.solution import Solution
from satedge_workflow_scheduler.interface.api import Result
from satedge_workflow_scheduler.scheduling.feasibility import Violation


def summary(result: Result) -> str:
    """The lines printed after a solve."""
    stats = result.statistics
    metrics = result.metrics
    solution = result.solution
    lines = [
        f"Istanza: {result.instance.name or '(senza nome)'}",
        f"Metodo: {stats.method}; scadenze: {result.deadline.value}",
        f"Stato: {solution.status.value}",
        f"Richieste accettate: {len(metrics.accepted_ids)} su {len(metrics.requests)}",
        _by_priority(result, Priority.URGENT, "urgenti"),
        _by_priority(result, Priority.NON_URGENT, "non urgenti"),
        f"Ritardo totale: {metrics.total_tardiness:.1f} s",
        f"Tempo di risposta medio: {_seconds(metrics.mean_response)}",
        f"Obiettivo: {_objective(solution)}",
        f"Tempo del solver: {_seconds(stats.solver_time_s)}",
        f"Tempo totale: {_seconds(stats.wall_time_s)}",
        # the bound of the solver is on the objective of the model, not on the one above:
        # it stays in the result file, and the gap says whether the solution is optimal
        f"Gap: {_number(stats.gap)}",
        f"Violazioni: {len(metrics.violations)}",
    ]
    return "\n".join(lines)


def violations(found: Sequence[Violation]) -> str:
    """One line per violation."""
    return "\n".join(f"violazione: {v}" for v in found)


def table(rows: Sequence[Mapping[str, object]]) -> str:
    """The rows as an aligned table, with the keys of the first row as header."""
    if not rows:
        return "nessun solutore"
    columns = list(rows[0])
    cells = [[_cell(row[c]) for c in columns] for row in rows]
    widths = [
        max(len(c), *(len(line[i]) for line in cells)) for i, c in enumerate(columns)
    ]
    header = "  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))
    body = [
        "  ".join(v.ljust(w) for v, w in zip(line, widths, strict=True))
        for line in cells
    ]
    return "\n".join([header, *body])


def _by_priority(result: Result, priority: Priority, label: str) -> str:
    metrics = result.metrics
    accepted = metrics.count(priority, accepted=True)
    total = accepted + metrics.count(priority, accepted=False)
    return f"  {label}: {accepted} su {total}"


def _objective(solution: Solution) -> str:
    if solution.objective is None:
        return "-"
    return f"{solution.objective.primary:.4g} (risposta {solution.objective.response:.1f} s)"


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f} s"


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _cell(value: object) -> str:
    return "-" if value is None else str(value)
