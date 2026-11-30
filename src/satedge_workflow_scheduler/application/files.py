"""Reading and writing of the files of the scheduler: instances, epoch states, solver configurations
and results.

They delegate to :mod:`satedge_workflow_scheduler.io`, and raise the errors of the application.
"""

from __future__ import annotations

from pathlib import Path

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.result import SolverConfig
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.nodes import NodeId
from satedge_workflow_scheduler.domain.solution import Schedule, Solution
from satedge_workflow_scheduler.io import files, results, writer


@translate_errors
def load_instance(
    path: str | Path,
    *,
    contact_plan: str | Path | None = None,
    online: str | Path | None = None,
) -> ProblemInstance:
    """The instance described by the YAML file at ``path``.

    ``contact_plan`` gives the visibility windows of the windowed links, and ``online`` the state
    of a planning epoch.

    Raises:
        FileAccessError: If a file does not exist or cannot be read.
        InvalidInputError: If a file does not match its format or describes an invalid instance;
            the message names the file and the field.
    """
    return files.load_instance(path, contact_plan=contact_plan, online=online)


@translate_errors
def load_online_state(path: str | Path) -> tuple[dict[NodeId, float], Schedule]:
    """The plan release of the satellites and the committed calendar of the file at ``path``.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    return files.load_online_state(path)


@translate_errors
def load_solver_config(path: str | Path) -> SolverConfig:
    """The solver configuration described by the YAML file at ``path``.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    return files.load_solver_config(path)


@translate_errors
def read_result(path: str | Path) -> Solution:
    """The solution stored in the JSON result file at ``path``.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    return results.read_result(path)


@translate_errors
def write_instance(path: str | Path, instance: ProblemInstance) -> None:
    """Write ``instance`` as a YAML file at ``path``, creating its folder.

    Raises:
        FileAccessError: If the file cannot be written.
        InvalidInputError: If the instance cannot be described by the file format.
    """
    writer.write_instance(path, instance)


@translate_errors
def write_online_state(path: str | Path, instance: ProblemInstance) -> None:
    """Write the epoch state of ``instance`` as a YAML file at ``path``, creating its folder.

    Raises:
        FileAccessError: If the file cannot be written.
    """
    writer.write_online_state(path, instance)
