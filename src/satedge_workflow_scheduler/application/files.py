"""Reading and writing of the files of the scheduler: instances, epoch states, solver configurations
and results.

Each file is read as a document by :mod:`satedge_workflow_scheduler.io`, then translated into the
domain by :mod:`.mapping`; writing goes the other way. The errors are those of the application.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.mapping import (
    deadline_from_document,
    instance_document,
    instance_from_document,
    online_document,
    plan_release_from_document,
    schedule_from_documents,
    solution_from_document,
    solver_config_from_document,
)
from satedge_workflow_scheduler.application.result import SolverConfig
from satedge_workflow_scheduler.common.errors import SchedulerError
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.nodes import NodeId
from satedge_workflow_scheduler.domain.solution import Schedule, Solution
from satedge_workflow_scheduler.io import (
    JSON,
    YAML,
    Codec,
    DocumentError,
    apply_contact_plan,
    codec_for,
    explicit_document,
    read_document,
    write_document,
)
from satedge_workflow_scheduler.io.documents import (
    ContactPlanDoc,
    InstanceDoc,
    OnlineDoc,
    ResultDoc,
    SolverDoc,
)
from satedge_workflow_scheduler.rules.deadline import DeadlineMode


@translate_errors
def load_instance(
    path: str | Path,
    *,
    contact_plan: str | Path | None = None,
    online: str | Path | None = None,
) -> ProblemInstance:
    """The instance described by the file at ``path``, in the format of its extension, YAML by default.

    ``contact_plan`` gives the visibility windows of the windowed links, and ``online`` the state
    of a planning epoch: the plan release of the satellites it lists, and the committed calendar.
    The name of the instance is the name of the file, unless the file gives one.

    Raises:
        FileAccessError: If a file does not exist or cannot be read.
        InvalidInputError: If a file does not match its format or describes an invalid instance;
            the message names the file and the field.
    """
    file = Path(path)
    doc = _read(file, InstanceDoc, YAML)
    if not doc.name:
        doc = doc.model_copy(update={"name": file.stem})
    plan = (
        None
        if contact_plan is None
        else _read(Path(contact_plan), ContactPlanDoc, YAML)
    )
    state = None if online is None else load_online_state(online)

    def translate() -> ProblemInstance:
        explicit = explicit_document(doc)
        if plan is not None:
            explicit = apply_contact_plan(explicit, plan)
        instance = instance_from_document(explicit)
        if state is None:
            return instance
        release, committed = state
        return dataclasses.replace(
            instance,
            plan_release={**instance.plan_release, **release},
            committed=committed,
        )

    return _naming(file, translate)


@translate_errors
def load_online_state(path: str | Path) -> tuple[dict[NodeId, float], Schedule]:
    """The plan release of the satellites and the committed calendar of the file at ``path``.

    A committed result is read from the file it names, relative to this file; the calendar is
    restricted to the requests the file lists, if it lists any.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    file = Path(path)
    doc = _read(file, OnlineDoc, YAML)
    committed = doc.committed
    stored = (
        None
        if committed.result is None
        else read_result(file.parent / committed.result)
    )

    def translate() -> tuple[dict[NodeId, float], Schedule]:
        if stored is None:
            schedule = schedule_from_documents(
                committed.executions, committed.transfers
            )
        else:
            schedule = stored.schedule
        if committed.requests is not None:
            schedule = schedule.restricted_to(committed.requests)
        return plan_release_from_document(doc), schedule

    return _naming(file, translate)


@translate_errors
def load_solver_config(path: str | Path) -> SolverConfig:
    """The solver configuration described by the file at ``path``, in the format of its extension, YAML by default.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    file = Path(path)
    doc = _read(file, SolverDoc, YAML)
    return _naming(file, lambda: solver_config_from_document(doc))


@translate_errors
def read_result(path: str | Path) -> Solution:
    """The solution stored in the result file at ``path``, in the format of its extension, JSON by default.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    return load_result(path)[0]


@translate_errors
def load_result(path: str | Path) -> tuple[Solution, DeadlineMode]:
    """The solution stored in the result file at ``path``, in the format of its extension, JSON by default, and the deadline mode
    it was found with.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    file = Path(path)
    doc = _read(file, ResultDoc, JSON)
    return _naming(
        file, lambda: (solution_from_document(doc), deadline_from_document(doc))
    )


@translate_errors
def write_instance(path: str | Path, instance: ProblemInstance) -> None:
    """Write ``instance`` as a file at ``path``, in the format of its extension, YAML by default, creating its folder.

    The instance is written explicit: its windows are written in full, so the file needs no
    contact plan to be read back.

    Raises:
        FileAccessError: If the file cannot be written.
        InvalidInputError: If the instance cannot be described by the file format.
    """
    _write(Path(path), instance_document(instance), YAML)


@translate_errors
def write_online_state(path: str | Path, instance: ProblemInstance) -> None:
    """Write the epoch state of ``instance`` as a file at ``path``, in the format of its extension, YAML by default, creating its
    folder.

    Raises:
        FileAccessError: If the file cannot be written.
    """
    _write(Path(path), online_document(instance), YAML)


def _read[Doc: BaseModel](path: Path, model: type[Doc], default: Codec) -> Doc:
    """The document at ``path``, in the format of its extension, or in ``default``."""
    return read_document(path, model, codec_for(path, default))


def _write(path: Path, document: BaseModel, default: Codec) -> None:
    """Write ``document`` at ``path``, in the format of its extension, or in ``default``."""
    write_document(path, document, codec_for(path, default))


def _naming[T](file: Path, translate: Callable[[], T]) -> T:
    """The value of ``translate``, with the name of ``file`` on the errors of the data it
    reads: the domain may reject what the document describes."""
    try:
        return translate()
    except (SchedulerError, ValueError) as error:
        raise DocumentError(f"{file}: {error}") from error
