"""The figures of a solve, ready to be shown: what a client prints or tabulates.

A client reads a :class:`Summary` instead of the solution and statistics inside a
:class:`Result`, so that it does not depend on how they are organised. The scheduler reports
how the solve went and whether the plan is valid; indicators of how the plan performs, such
as delays or resource use, belong to whoever executes it.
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
    stats = result.statistics
    objective = result.solution.objective
    accepted = set(result.solution.accepted_ids)
    requests = result.instance.requests
    urgent = [r.id for r in requests if r.priority is Priority.URGENT]
    non_urgent = [r.id for r in requests if r.priority is Priority.NON_URGENT]
    return Summary(
        instance=result.instance.name,
        method=stats.method,
        deadline=result.deadline.value,
        status=result.solution.status.value,
        requests=len(requests),
        accepted=len(accepted),
        urgent=len(urgent),
        urgent_accepted=len(accepted.intersection(urgent)),
        non_urgent=len(non_urgent),
        non_urgent_accepted=len(accepted.intersection(non_urgent)),
        objective=None if objective is None else objective.primary,
        objective_response_s=None if objective is None else objective.response,
        solver_time_s=stats.solver_time_s,
        wall_time_s=stats.wall_time_s,
        gap=stats.gap,
        violations=tuple(str(v) for v in result.violations),
    )
