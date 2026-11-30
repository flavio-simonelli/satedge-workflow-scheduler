"""The sequential heuristic places a task only on a satellite whose HPC it fits."""

from __future__ import annotations

from sample import sample_instance

from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import check
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver


def test_the_heuristic_avoids_an_hpc_too_small_for_the_task() -> None:
    instance = sample_instance(hpc_memory={"S1": 0.5})
    solution = SequentialSolver(SequentialConfig()).solve(instance)

    assert set(solution.accepted_ids) == {"r1", "r2"}
    assert {e.satellite for e in solution.schedule.executions} == {"S2"}
    assert not check(instance, solution, DeadlineMode.HARD)
