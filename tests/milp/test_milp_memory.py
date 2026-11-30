"""The MILP gives a task no window on a satellite whose HPC it does not fit, with or without
the reductions."""

from __future__ import annotations

import pytest
from sample import sample_instance

from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import check
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.milp.model_data import ModelData, TaskKey
from satedge_workflow_scheduler.solvers.milp.reductions import Reductions


@pytest.mark.parametrize("reduce", [Reductions.none, Reductions.exact])
def test_a_task_has_no_window_on_an_hpc_too_small(reduce: object) -> None:
    data = ModelData(sample_instance(hpc_memory={"S1": 0.5}), DeadlineMode.HARD)
    reductions = reduce(data)  # type: ignore[operator]
    task = TaskKey("r1", 0)

    assert reductions.task_windows(task, "S1") == ()
    assert reductions.task_windows(task, "S2")


@pytest.mark.parametrize("reductions", [True, False])
def test_the_milp_runs_every_task_on_an_hpc_it_fits(reductions: bool) -> None:
    pytest.importorskip("gurobipy")
    from satedge_workflow_scheduler.solvers.milp.backends.gurobi import GurobiBackend
    from satedge_workflow_scheduler.solvers.milp.solver import MilpSolver

    instance = sample_instance(hpc_memory={"S1": 0.5})
    config = MilpConfig(level=Level.PLMM_CAPACITY, reductions=reductions)
    solution = MilpSolver(config, GurobiBackend).solve(instance)

    assert {e.satellite for e in solution.schedule.executions} == {"S2"}
    assert not check(instance, solution, DeadlineMode.HARD)
