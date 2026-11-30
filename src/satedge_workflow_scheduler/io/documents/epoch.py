"""Document of an epoch file: the planning epoch the problem belongs to."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from satedge_workflow_scheduler.io.documents.base import Document, FileDocument
from satedge_workflow_scheduler.io.documents.schedule import ExecutionDoc, TransferDoc


class CommittedDoc(Document):
    """The committed calendar: a saved result, or the executions and transfers written here.

    Attributes:
        result: Path of a result file, relative to the epoch file; its calendar is committed.
        requests: With ``result``, only these requests are committed; all of them if omitted.
        executions: Inline executions, instead of ``result``.
        transfers: Inline transfers, instead of ``result``.
    """

    result: str | None = None
    requests: list[str] | None = None
    executions: list[ExecutionDoc] = Field(default_factory=list)
    transfers: list[TransferDoc] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        inline = bool(self.executions or self.transfers)
        if self.result is not None and inline:
            raise ValueError("give either 'result' or inline executions and transfers")
        if self.requests is not None and self.result is None:
            raise ValueError("'requests' filters a 'result': give 'result' too")
        return self


class EpochDoc(FileDocument):
    """The planning epoch: how far the plan reaches, when it reaches each satellite, and what
    an earlier plan has already fixed.

    Attributes:
        horizon_s: Latest instant at which an output can reach the ground station; the
            periodic windows of the timeline are repeated up to it.
        plan_release_s: Instant at which the plan reaches each satellite listed; ``null``
            means never. A satellite not listed receives it at time 0.
        committed: The calendar of the requests fixed by an earlier plan; empty if omitted.
    """

    horizon_s: float
    plan_release_s: dict[str, float | None] = Field(default_factory=dict)
    committed: CommittedDoc = Field(default_factory=CommittedDoc)
