"""The outcome of a solve, and how to save it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.mapping.result import result_document
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.solution import Solution
from satedge_workflow_scheduler.io import JSON, codec_for, write_document
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.rules.feasibility import Violation
from satedge_workflow_scheduler.solvers.milp.config import MilpConfig
from satedge_workflow_scheduler.solvers.run import SolverRun, SolveStatistics
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig

type SolverConfig = MilpConfig | SequentialConfig
"""The configuration of a solve: the MILP or the sequential heuristic."""


@dataclass(frozen=True)
class Result:
    """The outcome of one solve, with its statistics and the check of its plan.

    Attributes:
        instance: The instance that was solved.
        run: The solution and the statistics of the solve.
        deadline: The deadline mode the solve used.
        violations: The constraints of the model that the plan breaks; empty if it is valid.
    """

    instance: ProblemInstance
    run: SolverRun
    deadline: DeadlineMode
    violations: tuple[Violation, ...]

    @property
    def solution(self) -> Solution:
        """The solution found."""
        return self.run.solution

    @property
    def statistics(self) -> SolveStatistics:
        """The statistics of the solve."""
        return self.run.statistics


@translate_errors
def save_result(result: Result, path: str | Path) -> None:
    """Write ``result`` as a file at ``path``, in the format of its extension, JSON by default, creating its folder.

    Raises:
        FileAccessError: If the file cannot be written.
    """
    document = result_document(
        result.instance.name, result.run, result.deadline, result.violations
    )
    file = Path(path)
    write_document(file, document, codec_for(file, JSON))
