"""What the commands print and write: the summary of a solve, the violations, tables, error
messages, and the files the commands are asked to write."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from satedge_workflow_scheduler.application import (
    ApplicationError,
    FileAccessError,
    InfeasibleError,
    InternalError,
    InvalidInputError,
    SolveFailedError,
    SolverUnavailableError,
    Summary,
)
from satedge_workflow_scheduler.interface.cli.errors import (
    CliError,
    OutputFileError,
    UsageError,
)


def summary(figures: Summary) -> str:
    """The lines printed after a solve."""
    lines = [
        f"Istanza: {figures.instance or '(senza nome)'}",
        f"Metodo: {figures.method}; scadenze: {figures.deadline}",
        f"Stato: {figures.status}",
        f"Richieste accettate: {figures.accepted} su {figures.requests}",
        f"  urgenti: {figures.urgent_accepted} su {figures.urgent}",
        f"  non urgenti: {figures.non_urgent_accepted} su {figures.non_urgent}",
        f"Ritardo totale: {figures.total_tardiness_s:.1f} s",
        f"Tempo di risposta medio: {_seconds(figures.mean_response_s)}",
        f"Obiettivo: {_objective(figures)}",
        f"Tempo del solver: {_seconds(figures.solver_time_s)}",
        f"Tempo totale: {_seconds(figures.wall_time_s)}",
        # the bound of the solver is on the objective of the model, not on the one above:
        # it stays in the result file, and the gap says whether the solution is optimal
        f"Gap: {_number(figures.gap)}",
        f"Violazioni: {len(figures.violations)}",
    ]
    return "\n".join(lines)


def violations(found: Iterable[object]) -> str:
    """One line per violation, from its description."""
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


def error(found: ApplicationError | CliError) -> str:
    """The message of an error: what kind of problem it is, then what the error says.

    For an infeasible instance, one more line per request that causes it.
    """
    lines = [f"errore: {_kind(found)}: {found}"]
    if isinstance(found, InfeasibleError):
        lines += [f"  {request}: {reason}" for request, reason in found.reasons.items()]
    return "\n".join(lines)


def write_file(path: Path, text: str) -> None:
    """Write ``text`` to the file at ``path``, creating its folder; the newlines are kept as
    they are.

    Raises:
        OutputFileError: If the folder cannot be created or the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
    except OSError as cause:
        raise OutputFileError(
            f"impossibile scrivere {path}: {cause.strerror or cause}"
        ) from cause


def _kind(found: ApplicationError | CliError) -> str:
    """What kind of problem the error is, in words that suggest the remedy."""
    match found:
        case FileAccessError():
            return "file non accessibile"
        case InvalidInputError():
            return "dati non validi"
        case InfeasibleError():
            return "l'istanza non ha soluzione"
        case SolverUnavailableError():
            return "solutore non disponibile"
        case SolveFailedError():
            return "soluzione non trovata"
        case InternalError():
            return "errore interno, da segnalare"
        case UsageError():
            return "opzioni non valide"
        case OutputFileError():
            return "file di output non scrivibile"
        case _:
            return "errore"


def _objective(figures: Summary) -> str:
    if figures.objective is None or figures.objective_response_s is None:
        return "-"
    return f"{figures.objective:.4g} (risposta {figures.objective_response_s:.1f} s)"


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f} s"


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _cell(value: object) -> str:
    return "-" if value is None else str(value)
