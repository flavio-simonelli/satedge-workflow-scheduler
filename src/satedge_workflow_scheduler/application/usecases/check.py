"""Check a stored result against its instance."""

from __future__ import annotations

from pathlib import Path

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.files import load_result
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.rules.feasibility import Violation, check


@translate_errors
def check_result(instance: ProblemInstance, path: str | Path) -> tuple[Violation, ...]:
    """The violations of the constraints of the model in the result file at ``path``.

    The result is checked with the deadline mode it was found with. An empty tuple means that
    the result is valid.

    Raises:
        FileAccessError: If the file does not exist or cannot be read.
        InvalidInputError: If the file does not match the result format.
    """
    solution, deadline = load_result(path)
    return check(instance, solution, deadline)
