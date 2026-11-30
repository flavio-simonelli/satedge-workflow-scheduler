"""The figures of a solve, ready to be shown: what a client prints or tabulates.

A client reads a :class:`Summary` instead of the metrics and statistics inside a
:class:`Result`, so that it does not depend on how they are organised.
"""

from __future__ import annotations

from dataclasses import dataclass

from satedge_workflow_scheduler.application.result import Result
from satedge_workflow_scheduler.domain.requests import Priority


@dataclass(frozen=True)
class Summary:
    """The figures of one solve.

    Attributes:
        instance: Name of the instance, empty if it has none.
        method: The solution method that ran.
        deadline: The deadline mode of the solve.
        status: How the solver ended.
        requests: Number of requests of the instance.
        accepted: Number of accepted requests.
        urgent: Number of urgent requests.
        urgent_accepted: Number of accepted urgent requests.
        non_urgent: Number of non-urgent requests.
        non_urgent_accepted: Number of accepted non-urgent requests.
        total_tardiness_s: Sum of the tardiness of the accepted requests.
        mean_response_s: Mean response time of the accepted requests; ``None`` if none is.
        objective: Value of the objective; ``None`` if the solver reports none.
        objective_response_s: Response term of the objective; ``None`` as ``objective``.
        solver_time_s: Time spent by the solver; ``None`` if it reports none.
        wall_time_s: Time of the whole solve; ``None`` if it was not measured.
        gap: Relative gap of the MILP; ``None`` for the heuristic.
        violations: One description per violation of the constraints of the model.
    """

    instance: str
    method: str
    deadline: str
    status: str
    requests: int
    accepted: int
    urgent: int
    urgent_accepted: int
    non_urgent: int
    non_urgent_accepted: int
    total_tardiness_s: float
    mean_response_s: float | None
    objective: float | None
    objective_response_s: float | None
    solver_time_s: float | None
    wall_time_s: float | None
    gap: float | None
    violations: tuple[str, ...]

    @property
    def rejected(self) -> int:
        """Number of rejected requests."""
        return self.requests - self.accepted


def summarize(result: Result) -> Summary:
    """The figures of ``result``."""
    metrics = result.metrics
    stats = result.statistics
    objective = result.solution.objective
    urgent_accepted = metrics.count(Priority.URGENT, accepted=True)
    non_urgent_accepted = metrics.count(Priority.NON_URGENT, accepted=True)
    return Summary(
        instance=result.instance.name,
        method=stats.method,
        deadline=result.deadline.value,
        status=result.solution.status.value,
        requests=len(metrics.requests),
        accepted=len(metrics.accepted_ids),
        urgent=urgent_accepted + metrics.count(Priority.URGENT, accepted=False),
        urgent_accepted=urgent_accepted,
        non_urgent=non_urgent_accepted
        + metrics.count(Priority.NON_URGENT, accepted=False),
        non_urgent_accepted=non_urgent_accepted,
        total_tardiness_s=metrics.total_tardiness,
        mean_response_s=metrics.mean_response,
        objective=None if objective is None else objective.primary,
        objective_response_s=None if objective is None else objective.response,
        solver_time_s=stats.solver_time_s,
        wall_time_s=stats.wall_time_s,
        gap=stats.gap,
        violations=tuple(str(v) for v in metrics.violations),
    )
