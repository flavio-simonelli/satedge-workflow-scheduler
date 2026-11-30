"""A committed request with only its future in the instance: its PLMM occupancy, the check of
its calendar, and the plan of the new requests around it."""

from __future__ import annotations

import dataclasses

import pytest
from sample import sample_instance

from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.solution import (
    RequestOutcome,
    Schedule,
    Solution,
    SolveStatus,
    TaskExecution,
    Transfer,
)
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import Constraint, check
from satedge_workflow_scheduler.rules.plmm_occupancy import plmm_intervals
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver

# r2 has its raw data (1 Gb) on S2 and one task, whose output (2 Gb) goes down on S2 -> G
# (2 Gbps, latency 5 s). Its task lasts 1 + 5 + 2 = 8 s on S2.
DOWN = Transfer("r2", 1, "S2", "G", 10.0, 11.0)
TASK = TaskExecution("r2", 0, "S2", 60.0, 68.0)
DOWN_AFTER_TASK = Transfer("r2", 1, "S2", "G", 70.0, 71.0)


def _instance(committed: Schedule, r2_release: float = 0.0) -> ProblemInstance:
    instance = sample_instance()
    requests = tuple(
        dataclasses.replace(r, release=r2_release) if r.id == "r2" else r
        for r in instance.requests
    )
    return dataclasses.replace(instance, requests=requests, committed=committed)


def _only_committed(instance: ProblemInstance, delivery: float) -> Solution:
    """The committed calendar alone, with r1 rejected."""
    return Solution(
        schedule=instance.committed,
        outcomes=(
            RequestOutcome("r1", accepted=False, rejection_reason="test"),
            RequestOutcome("r2", accepted=True, delivery_time=delivery),
        ),
        status=SolveStatus.FEASIBLE,
    )


def test_an_output_produced_in_the_past_is_in_the_plmm_from_time_zero() -> None:
    instance = _instance(Schedule(transfers=(DOWN,)))
    occupancies = plmm_intervals(instance, (), instance.committed.transfers)

    (item,) = occupancies["S2"]
    assert (item.data_index, item.size, item.start, item.end) == (1, 2.0, 0.0, 11.0)


def test_raw_data_released_in_the_future_is_in_the_plmm_from_its_release() -> None:
    committed = Schedule(executions=(TASK,), transfers=(DOWN_AFTER_TASK,))
    instance = _instance(committed, r2_release=50.0)
    occupancies = plmm_intervals(instance, committed.executions, committed.transfers)

    raw = [i for i in occupancies["S2"] if i.data_index == 0]
    assert [(i.start, i.end) for i in raw] == [(50.0, 68.0)]


def test_a_future_only_calendar_is_valid() -> None:
    instance = _instance(Schedule(transfers=(DOWN,)))
    assert check(instance, _only_committed(instance, 16.0), DeadlineMode.HARD) == ()


def test_a_committed_task_cannot_use_its_raw_data_before_the_release() -> None:
    committed = Schedule(executions=(TASK,), transfers=(DOWN_AFTER_TASK,))
    instance = _instance(committed, r2_release=65.0)
    found = check(instance, _only_committed(instance, 76.0), DeadlineMode.HARD)
    assert {v.constraint for v in found} == {Constraint.ARRIVAL}


def test_the_final_output_of_a_committed_request_must_reach_the_ground() -> None:
    instance = _instance(Schedule(executions=(TASK,)))
    found = check(instance, _only_committed(instance, 76.0), DeadlineMode.HARD)
    assert Constraint.PATH in {v.constraint for v in found}
    assert any("instead of the ground station" in v.message for v in found)


def test_a_committed_transfer_under_way_at_time_zero_needs_no_full_duration() -> None:
    under_way = Transfer("r2", 1, "S2", "G", 0.0, 0.3)
    instance = _instance(Schedule(transfers=(under_way,)))
    assert check(instance, _only_committed(instance, 5.3), DeadlineMode.HARD) == ()


@pytest.mark.parametrize(
    "committed",
    [
        Schedule(transfers=(DOWN,)),
        Schedule(executions=(TASK,), transfers=(DOWN_AFTER_TASK,)),
    ],
)
def test_the_heuristic_plans_the_new_requests_around_the_committed_future(
    committed: Schedule,
) -> None:
    instance = _instance(committed)
    solution = SequentialSolver(SequentialConfig()).solve(instance)

    assert set(solution.accepted_ids) == {"r1", "r2"}
    assert solution.schedule.restricted_to(["r2"]) == committed
    assert check(instance, solution, DeadlineMode.HARD) == ()


def test_a_transfer_under_way_at_time_zero_puts_the_data_on_its_target_from_zero() -> (
    None
):
    # r2 is on S1 and is sent to S2 from before time 0, then on to the ground
    hop = Transfer("r2", 1, "S1", "S2", 0.0, 1.5)
    down = Transfer("r2", 1, "S2", "G", 10.0, 11.0)
    instance = _instance(Schedule(transfers=(hop, down)))
    occupancies = plmm_intervals(instance, (), instance.committed.transfers)

    (on_s2,) = occupancies["S2"]
    assert (on_s2.start, on_s2.end) == (0.0, 11.0)


def test_the_output_of_a_task_under_way_is_never_in_the_plmm_before_zero() -> None:
    # the task ends at 1 s, but writing its 2 Gb output takes 2 s
    under_way = TaskExecution("r2", 0, "S2", 0.0, 1.0)
    committed = Schedule(executions=(under_way,), transfers=(DOWN,))
    instance = _instance(committed)
    occupancies = plmm_intervals(instance, committed.executions, committed.transfers)

    output = [i for i in occupancies["S2"] if i.data_index == 1]
    assert [(i.start, i.end) for i in output] == [(0.0, 11.0)]
