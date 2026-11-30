"""Document of a result file."""

from __future__ import annotations

from pydantic import Field

from satedge_workflow_scheduler.io.documents.base import SCHEMA_VERSION, Document
from satedge_workflow_scheduler.io.documents.schedule import ExecutionDoc, TransferDoc


class RequestResultDoc(Document):
    """Outcome of one request: its delivery if accepted, why it was rejected otherwise."""

    id: str
    accepted: bool
    delivery_s: float | None = None
    rejection_reason: str | None = None


class ObjectiveDoc(Document):
    """The two terms of the objective."""

    primary: float
    response: float


class StatisticsDoc(Document):
    """What the solve cost; a field is ``null`` if the method does not report it."""

    method: str
    wall_time_s: float | None = None
    solver_time_s: float | None = None
    bound: float | None = None
    gap: float | None = None
    nodes: float | None = None
    rounds: int = 1
    binary_variables: int | None = None
    constraints: int | None = None


class ViolationDoc(Document):
    """A rule that the solution breaks."""

    constraint: str
    request: str | None = None
    message: str


class ResultDoc(Document):
    """The result of one solve, as written to the JSON file.

    The schedule and the outcomes are enough to rebuild the solution; the violations are the
    check of the plan against the model, empty if it is valid.
    """

    schema_version: str = SCHEMA_VERSION
    instance: str
    deadline: str
    status: str
    objective: ObjectiveDoc | None = None
    statistics: StatisticsDoc
    requests: list[RequestResultDoc] = Field(default_factory=list)
    executions: list[ExecutionDoc] = Field(default_factory=list)
    transfers: list[TransferDoc] = Field(default_factory=list)
    violations: list[ViolationDoc] = Field(default_factory=list)
