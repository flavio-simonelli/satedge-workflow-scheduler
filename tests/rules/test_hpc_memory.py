"""The memory of the HPC: a task runs only on a satellite whose HPC it fits."""

from __future__ import annotations

import dataclasses

from sample import sample_instance

from satedge_workflow_scheduler.rules.bounds import request_bounds
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import Constraint, check
from satedge_workflow_scheduler.rules.screening import unrealizable_reason
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver


def test_a_task_has_no_window_on_a_satellite_whose_hpc_it_does_not_fit() -> None:
    instance = sample_instance(hpc_memory={"S1": 0.5})
    bounds = request_bounds(instance, instance.request("r1"), limit=500.0)

    assert bounds.executable_satellites(0) == ("S2",)
    assert not bounds.compatible_windows(0, "S1")


def test_a_task_that_fits_no_hpc_is_rejected_for_its_memory() -> None:
    instance = sample_instance(hpc_memory={"S1": 0.5, "S2": 0.5})
    request = instance.request("r1")
    reason = unrealizable_reason(
        request, request_bounds(instance, request, limit=500.0), instance.network
    )

    assert (
        reason == "il task 1 richiede 1 Gb di memoria, più dell'HPC di ogni satellite"
    )


def test_the_checker_reports_a_task_on_an_hpc_too_small_for_it() -> None:
    instance = sample_instance()
    solution = SequentialSolver(SequentialConfig()).solve(instance)
    execution = solution.schedule.executions[0]
    smaller = sample_instance(hpc_memory={execution.satellite: 0.5})

    found = check(smaller, solution, DeadlineMode.HARD)
    assert Constraint.HPC_MEMORY in {v.constraint for v in found}
    assert not check(instance, solution, DeadlineMode.HARD)


def test_a_task_fits_an_hpc_of_exactly_its_memory() -> None:
    instance = sample_instance(hpc_memory={"S1": 1.0, "S2": 1.0})
    request = instance.request("r1")
    assert request.fits(0, instance.network.satellite("S1"))
    smaller = dataclasses.replace(
        instance.network.satellite("S1"), hpc_memory_capacity=0.99
    )
    assert not request.fits(0, smaller)
