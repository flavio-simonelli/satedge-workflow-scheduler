"""Translation between a result document and the outcome of a solve."""

from __future__ import annotations

from collections.abc import Iterable

from satedge_workflow_scheduler.application.mapping.schedule import (
    execution_documents,
    schedule_from_documents,
    transfer_documents,
)
from satedge_workflow_scheduler.domain.solution import (
    ObjectiveValue,
    RequestOutcome,
    Solution,
    SolveStatus,
)
from satedge_workflow_scheduler.io.documents import (
    ObjectiveDoc,
    RequestResultDoc,
    ResultDoc,
    StatisticsDoc,
    ViolationDoc,
)
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import Violation
from satedge_workflow_scheduler.solvers.run import SolverRun


def result_document(
    instance_name: str,
    run: SolverRun,
    mode: DeadlineMode,
    violations: Iterable[Violation],
) -> ResultDoc:
    """The document of ``run``, the solve of the instance ``instance_name`` under the deadline
    ``mode``, with the ``violations`` found by checking its plan."""
    solution = run.solution
    stats = run.statistics
    return ResultDoc(
        instance=instance_name,
        deadline=mode.value,
        status=solution.status.value,
        objective=_objective_document(solution.objective),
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
        requests=[
            RequestResultDoc(
                id=o.request_id,
                accepted=o.accepted,
                delivery_s=o.delivery_time,
                rejection_reason=o.rejection_reason,
            )
            for o in solution.outcomes
        ],
        executions=execution_documents(solution.schedule),
        transfers=transfer_documents(solution.schedule),
        violations=[
            ViolationDoc(
                constraint=v.constraint.value,
                request=v.request_id,
                message=v.message,
            )
            for v in violations
        ],
    )


def solution_from_document(document: ResultDoc) -> Solution:
    """The solution described by a result document.

    Raises:
        InstanceError, ValueError: If the domain rejects the solution, or its status is unknown.
    """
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


def deadline_from_document(document: ResultDoc) -> DeadlineMode:
    """The deadline mode the result was found with.

    Raises:
        ValueError: If the mode is unknown.
    """
    return DeadlineMode(document.deadline)


def _objective_document(value: ObjectiveValue | None) -> ObjectiveDoc | None:
    if value is None:
        return None
    return ObjectiveDoc(primary=value.primary, response=value.response)
