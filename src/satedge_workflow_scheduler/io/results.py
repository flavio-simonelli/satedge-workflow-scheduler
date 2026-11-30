"""The result of a solve as a JSON file, and its reading back into a solution."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from satedge_workflow_scheduler.common.errors import SchedulerError
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.solution import (
    ObjectiveValue,
    RequestOutcome,
    Solution,
    SolveStatus,
)
from satedge_workflow_scheduler.io.documents import (
    ExecutionDoc,
    ObjectiveDoc,
    RequestResultDoc,
    ResultDoc,
    StatisticsDoc,
    TransferDoc,
    ViolationDoc,
)
from satedge_workflow_scheduler.io.errors import DocumentError
from satedge_workflow_scheduler.io.reading import describe_validation_error
from satedge_workflow_scheduler.io.textfile import read_text, write_text
from satedge_workflow_scheduler.io.translate.schedule import schedule_from_documents
from satedge_workflow_scheduler.scheduling.deadline import DeadlineMode
from satedge_workflow_scheduler.scheduling.feasibility import Violation
from satedge_workflow_scheduler.solvers.run import SolverRun

GENERATOR = "satedge-workflow-scheduler"


def result_document(
    instance: ProblemInstance,
    run: SolverRun,
    mode: DeadlineMode,
    violations: Iterable[Violation],
) -> ResultDoc:
    """The document of ``run``, the solve of ``instance`` under the deadline ``mode``, with the
    ``violations`` found by checking its plan."""
    solution = run.solution
    stats = run.statistics
    return ResultDoc(
        instance=instance.name,
        deadline=mode.value,
        status=solution.status.value,
        objective=_objective(solution.objective),
        statistics=StatisticsDoc(
            method=stats.method,
            wall_time_s=stats.wall_time_s,
            solver_time_s=stats.solver_time_s,
            bound=stats.bound,
            gap=stats.gap,
            nodes=stats.nodes,
            rounds=stats.rounds,
            binary_variables=stats.binary_variables,
            constraints=stats.constraints,
        ),
        requests=_requests(solution.outcomes),
        executions=[
            ExecutionDoc(
                request=e.request_id,
                task=e.task_index,
                satellite=e.satellite,
                start_s=e.start,
                end_s=e.end,
            )
            for e in solution.schedule.executions
        ],
        transfers=[
            TransferDoc(
                request=t.request_id,
                data=t.data_index,
                source=t.source,
                target=t.target,
                start_s=t.start,
                end_s=t.end,
            )
            for t in solution.schedule.transfers
        ],
        violations=[
            ViolationDoc(
                constraint=v.constraint.value,
                request=v.request_id,
                message=v.message,
            )
            for v in violations
        ],
    )


def write_result(
    path: str | Path,
    instance: ProblemInstance,
    run: SolverRun,
    mode: DeadlineMode,
    violations: Iterable[Violation],
) -> None:
    """Write the result of ``run`` to the JSON file at ``path``, creating its folder.

    Raises:
        DocumentError: If the file cannot be written.
    """
    document = result_document(instance, run, mode, violations)
    write_text(Path(path), document.model_dump_json(indent=2) + "\n")


def read_result(path: str | Path) -> Solution:
    """The solution stored in the JSON file at ``path``.

    Raises:
        DocumentError: If the file cannot be read, does not match the result format, or
            describes a solution that the domain rejects.
    """
    return load_result(path)[0]


def load_result(path: str | Path) -> tuple[Solution, DeadlineMode]:
    """The solution stored in the JSON file at ``path``, and the deadline mode it was found with.

    Raises:
        DocumentError: As :func:`read_result`.
    """
    file = Path(path)
    text = read_text(file)
    try:
        document = ResultDoc.model_validate_json(text)
    except ValidationError as error:
        raise DocumentError(describe_validation_error(file, error)) from error
    try:
        return solution_from_document(document), DeadlineMode(document.deadline)
    except (SchedulerError, ValueError) as error:
        raise DocumentError(f"{file}: {error}") from error


def solution_from_document(document: ResultDoc) -> Solution:
    """The solution described by a result document."""
    schedule = schedule_from_documents(document.executions, document.transfers)
    outcomes = tuple(
        RequestOutcome(
            r.id,
            r.accepted,
            delivery_time=r.delivery_s if r.accepted else None,
            rejection_reason=None if r.accepted else r.rejection_reason,
        )
        for r in document.requests
    )
    objective = None
    if document.objective is not None:
        objective = ObjectiveValue(
            document.objective.primary, document.objective.response
        )
    return Solution(
        schedule=schedule,
        outcomes=outcomes,
        status=SolveStatus(document.status),
        objective=objective,
    )


def _objective(value: ObjectiveValue | None) -> ObjectiveDoc | None:
    if value is None:
        return None
    return ObjectiveDoc(primary=value.primary, response=value.response)


def _requests(outcomes: Iterable[RequestOutcome]) -> list[RequestResultDoc]:
    return [
        RequestResultDoc(
            id=o.request_id,
            accepted=o.accepted,
            delivery_s=o.delivery_time,
            rejection_reason=o.rejection_reason,
        )
        for o in outcomes
    ]
