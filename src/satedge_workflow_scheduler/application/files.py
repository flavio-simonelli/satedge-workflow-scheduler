"""Reading and writing of the files of the scheduler: scenarios, solver configurations and
results.

Each file is read as a document by :mod:`satedge_workflow_scheduler.io`, then translated into the
domain by :mod:`.mapping`; writing goes the other way. The errors are those of the application.

A scenario is an index: it names, by path relative to itself, the constellation, timeline,
requests and epoch files that together describe one problem.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.mapping import (
    ScenarioDocuments,
    deadline_from_document,
    instance_from_documents,
    scenario_documents,
    schedule_from_documents,
    solution_from_document,
    solver_config_from_document,
)
from satedge_workflow_scheduler.application.result import SolverConfig
from satedge_workflow_scheduler.common.errors import SchedulerError
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.solution import Schedule, Solution
from satedge_workflow_scheduler.io import (
    JSON,
    YAML,
    Codec,
    DocumentError,
    codec_for,
    explicit_timeline,
    read_document,
    write_document,
)
from satedge_workflow_scheduler.io.documents import (
    ConstellationDoc,
    EpochDoc,
    RequestsDoc,
    ResultDoc,
    ScenarioDoc,
    SolverDoc,
    TimelineDoc,
)
from satedge_workflow_scheduler.rules.deadline import DeadlineMode


@translate_errors
def load_instance(path: str | Path) -> ProblemInstance:
    """The instance described by the scenario file at ``path`` and the files it names.

    Each file is read in the format of its extension, YAML by default. The name of the instance
    is the name of the scenario file, unless the scenario gives one.

    Raises:
        FileAccessError: If a file does not exist or cannot be read.
        InvalidInputError: If a file does not match its format, the timeline does not cover the
            constellation, or the files describe an invalid instance; the message names the
            file and, where possible, the field.
    """
    file = Path(path)
    scenario = _read(file, ScenarioDoc, YAML)
    folder = file.parent
    constellation = _read(folder / scenario.constellation, ConstellationDoc, YAML)
    timeline_file = folder / scenario.timeline
    timeline = _read(timeline_file, TimelineDoc, YAML)
    requests = _read(folder / scenario.requests, RequestsDoc, YAML)
    epoch_file = folder / scenario.epoch
    epoch = _read(epoch_file, EpochDoc, YAML)
    committed = _committed(epoch_file, epoch)

    explicit = _naming(
        timeline_file,
        lambda: explicit_timeline(timeline, constellation, epoch.horizon_s),
    )
    docs = ScenarioDocuments(constellation, explicit, requests, epoch)
    instance = _naming(
        file, lambda: instance_from_documents(scenario.name or file.stem, docs)
    )
    return _naming(
        epoch_file, lambda: dataclasses.replace(instance, committed=committed)
    )


@translate_errors
def write_scenario(path: str | Path, instance: ProblemInstance) -> None:
    """Write ``instance`` as a scenario file at ``path``, with the files it names beside it.

    The files are ``constellation``, ``timeline``, ``requests`` and ``epoch``, in the format of
    the extension of ``path``, YAML by default. The timeline is written explicit and the
    committed calendar inline, so the scenario needs no other file to be read back.

    Raises:
        FileAccessError: If a file cannot be written.
        InvalidInputError: If the instance cannot be described by the file format.
    """
    file = Path(path)
    codec = codec_for(file, YAML)
    suffix = file.suffix if file.suffix.lower() in codec.suffixes else ".yaml"
    docs = scenario_documents(instance)
    parts: dict[str, BaseModel] = {
        "constellation": docs.constellation,
        "timeline": docs.timeline,
        "requests": docs.requests,
        "epoch": docs.epoch,
    }
    names = {part: f"{part}{suffix}" for part in parts}
    for part, document in parts.items():
        write_document(file.parent / names[part], document, codec)
    write_document(file, ScenarioDoc(name=instance.name, **names), codec)


@translate_errors
def load_solver_config(path: str | Path) -> SolverConfig:
    """The solver configuration described by the file at ``path``, in the format of its
    extension, YAML by default.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    file = Path(path)
    doc = _read(file, SolverDoc, YAML)
    return _naming(file, lambda: solver_config_from_document(doc))


@translate_errors
def read_result(path: str | Path) -> Solution:
    """The solution stored in the result file at ``path``, in the format of its extension,
    JSON by default.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    return load_result(path)[0]


@translate_errors
def load_result(path: str | Path) -> tuple[Solution, DeadlineMode]:
    """The solution stored in the result file at ``path``, in the format of its extension,
    JSON by default, and the deadline mode it was found with.

    Raises:
        FileAccessError, InvalidInputError: As :func:`load_instance`.
    """
    file = Path(path)
    doc = _read(file, ResultDoc, JSON)
    return _naming(
        file, lambda: (solution_from_document(doc), deadline_from_document(doc))
    )


def _committed(file: Path, epoch: EpochDoc) -> Schedule:
    """The committed calendar of the epoch file at ``file``.

    A committed result is read from the file it names, relative to the epoch file; the calendar
    is restricted to the requests the epoch lists, if it lists any.
    """
    committed = epoch.committed
    stored = (
        None
        if committed.result is None
        else read_result(file.parent / committed.result)
    )

    def translate() -> Schedule:
        if stored is None:
            schedule = schedule_from_documents(
                committed.executions, committed.transfers
            )
        else:
            schedule = stored.schedule
        if committed.requests is not None:
            schedule = schedule.restricted_to(committed.requests)
        return schedule

    return _naming(file, translate)


def _read[Doc: BaseModel](path: Path, model: type[Doc], default: Codec) -> Doc:
    """The document at ``path``, in the format of its extension, or in ``default``."""
    return read_document(path, model, codec_for(path, default))


def _naming[T](file: Path, translate: Callable[[], T]) -> T:
    """The value of ``translate``, with the name of ``file`` on the errors of the data it
    reads: the domain may reject what the document describes."""
    try:
        return translate()
    except (SchedulerError, ValueError) as error:
        raise DocumentError(f"{file}: {error}") from error
