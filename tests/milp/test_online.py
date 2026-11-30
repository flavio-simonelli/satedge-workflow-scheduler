"""Tests of the online state of the MILP: the plan has a release, and the committed requests are
out of the model, with what they still have to do taken from the new requests."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest
from sample import Built, build, online_instance, sample_instance

from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.solution import Schedule, Solution, Transfer
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import check
from satedge_workflow_scheduler.solvers.errors import SolverError
from satedge_workflow_scheduler.solvers.milp.backends.fake_recording import (
    FakeRecordingBackend,
)
from satedge_workflow_scheduler.solvers.milp.blocks.base import ConstraintBlock
from satedge_workflow_scheduler.solvers.milp.blocks.link_window import LinkWindowBlock
from satedge_workflow_scheduler.solvers.milp.blocks.online import (
    PlanReleaseTasksBlock,
    PlanReleaseTransfersBlock,
)
from satedge_workflow_scheduler.solvers.milp.blocks.path import PathBlock
from satedge_workflow_scheduler.solvers.milp.blocks.store_and_forward import (
    StoreAndForwardBlock,
)
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.milp.expr import Sense
from satedge_workflow_scheduler.solvers.milp.model_data import DataKey, TaskKey
from satedge_workflow_scheduler.solvers.milp.solver import MilpSolver
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver

HARD = DeadlineMode.HARD


def _built(release_s1: float = 20.0) -> Built:
    instance = online_instance({"S1": release_s1, "S2": 0.0})
    blocks: list[ConstraintBlock[Any]] = [
        PathBlock(),
        StoreAndForwardBlock(),
        LinkWindowBlock(),
        PlanReleaseTasksBlock(),
        PlanReleaseTransfersBlock(),
    ]
    return build(blocks, instance=instance)


def test_a_committed_request_has_no_variable_in_the_model() -> None:
    built = _built()
    assert built.ctx.data.request_ids == ("r1",)
    assert not [v for v in built.backend.variables if "r2" in v.name]


def test_a_new_task_starts_after_the_release_of_the_plan() -> None:
    built = _built()
    v = built.ctx.variables
    task = TaskKey("r1", 0)
    row = built.row(f"release-task[{task}]")
    # (30) t − 20 x_{S1} ≥ 0: the plan reaches S1 at 20 and S2 at 0
    assert row.sense is Sense.GE
    assert row.terms[v.t(task)] == pytest.approx(1.0)
    assert row.terms[v.u(task, "S1", 0)] == pytest.approx(-20.0)
    assert all(v.u(task, "S2", w) not in row.terms for w in v.windows(task, "S2"))


def test_a_satellite_the_plan_never_reaches_is_not_used_by_new_requests() -> None:
    built = _built(release_s1=math.inf)
    row = built.row(f"unreached-task[{TaskKey('r1', 0)},S1]")
    assert row.sense is Sense.EQ
    assert row.rhs == pytest.approx(0.0)
    # no new data leaves S1: arc 0 is S1 → S2
    assert built.row(f"unreached-arc[{DataKey('r1', 0)},0]").rhs == pytest.approx(0.0)


def test_the_solver_adds_the_release_blocks_when_the_plan_arrives_late() -> None:
    instance = online_instance({"S1": 20.0, "S2": 0.0})
    backend = FakeRecordingBackend()
    solver = MilpSolver(MilpConfig(level=Level.ROUTING), lambda: backend)
    with pytest.raises(SolverError):
        # the fake backend does not solve: what matters are the rows it received
        solver.solve(instance)
    names = {row.name.split("[")[0] for row in backend.rows}
    assert {"release-task", "release-transmission"} <= names


# --- with Gurobi ------------------------------------------------------------------------


def _milp(instance: ProblemInstance, level: Level = Level.PLMM_CAPACITY) -> Solution:
    pytest.importorskip("gurobipy")
    from satedge_workflow_scheduler.solvers.milp.backends.gurobi import GurobiBackend

    config = MilpConfig(level=level, deadline=HARD)
    return MilpSolver(config, GurobiBackend).solve(instance)


def _deliveries(solution: Solution) -> dict[str, float | None]:
    return {o.request_id: o.delivery_time for o in solution.outcomes if o.accepted}


@pytest.mark.parametrize(
    "level", [Level.ROUTING, Level.LINK_CONTENTION, Level.PLMM_CAPACITY]
)
def test_a_complete_committed_calendar_is_kept_and_planned_around(level: Level) -> None:
    instance = online_instance({"S1": 20.0, "S2": 0.0})
    solution = _milp(instance, level)

    assert check(instance, solution, HARD) == ()
    assert solution.schedule.restricted_to(["r2"]) == instance.committed
    # r2 is delivered at 8 + 1 + 5 = 14; r1 waits for the plan on S1 until 20:
    # tasks on S1 in [20, 35] and [35, 59], then S1 → S2 at 59 and S2 → G at 61, so 66.5
    assert _deliveries(solution) == pytest.approx({"r2": 14.0, "r1": 66.5})


def test_a_request_whose_origin_the_plan_never_reaches_is_rejected() -> None:
    instance = online_instance({"S1": math.inf, "S2": 0.0})
    solution = _milp(instance)
    assert check(instance, solution, HARD) == ()
    assert _deliveries(solution).keys() == {"r2"}


def test_a_transmission_under_way_at_time_zero_delivers_at_its_end() -> None:
    # the task of r2 ran in the past; its output is going down S2 → G until 0.4
    under_way = Transfer("r2", 1, "S2", "G", 0.0, 0.4)
    instance = dataclasses.replace(
        sample_instance(), committed=Schedule(transfers=(under_way,))
    )
    solution = _milp(instance)

    assert check(instance, solution, HARD) == ()
    assert _deliveries(solution)["r2"] == pytest.approx(5.4)


def test_the_committed_data_take_room_in_the_plmm_of_the_new_ones() -> None:
    # the output of r2 (2 Gb) waits on S2 until it goes down at [10, 11]: with a PLMM of
    # 2.5 Gb on S2, the data of r1 cannot pass through S2 before 11
    down = Transfer("r2", 1, "S2", "G", 10.0, 11.0)
    instance = dataclasses.replace(
        sample_instance(plmm_capacity={"S2": 2.5}),
        committed=Schedule(transfers=(down,)),
    )
    milp = _milp(instance)
    heuristic = SequentialSolver(SequentialConfig()).solve(instance)

    assert check(instance, milp, HARD) == ()
    assert check(instance, heuristic, HARD) == ()
    assert milp.objective is not None
    assert heuristic.objective is not None
    # the MILP is optimal: it rejects no more, and it delivers no later in total
    assert milp.objective.primary <= heuristic.objective.primary + 1e-6
    assert milp.objective.response <= heuristic.objective.response + 1e-6
    assert all(
        t.end <= 10.0 or t.start >= 11.0
        for t in milp.schedule.transfers
        if t.request_id == "r1" and t.target == "S2"
    )
