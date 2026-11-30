"""Document of a timeline file: when each link and each computing unit is available.

Each entry says how by its ``kind``: ``always``; ``periodic``, with the fields of the pattern;
or ``windows``, with the list of windows.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from satedge_workflow_scheduler.io.documents.base import Document, FileDocument


class WindowDoc(Document):
    """A window of time, in seconds."""

    start_s: float
    end_s: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("a window must end after it starts")
        return self


class _Periodic(Document):
    """Windows that repeat: one every ``period_s``, starting at ``phase_s`` plus a multiple of
    the period, lasting ``duration_s``.

    The pattern repeats before and after the phase; the windows are kept within the horizon.
    """

    period_s: float
    phase_s: float
    duration_s: float

    @model_validator(mode="after")
    def _repeatable(self) -> Self:
        if not 0 < self.duration_s < self.period_s:
            raise ValueError(
                "duration_s must be positive and shorter than period_s; "
                "a resource never off is of kind 'always'"
            )
        return self


class _Link(Document):
    """The link between ``a`` and ``b``, in either order."""

    a: str
    b: str


class LinkAlwaysDoc(_Link):
    """A link always available."""

    kind: Literal["always"]


class LinkPeriodicDoc(_Periodic, _Link):
    """A link available in periodic windows."""

    kind: Literal["periodic"]


class LinkWindowsDoc(_Link):
    """A link available in the windows listed; never, if the list is empty."""

    kind: Literal["windows"]
    windows: list[WindowDoc]


type LinkTimelineDoc = Annotated[
    LinkAlwaysDoc | LinkPeriodicDoc | LinkWindowsDoc, Field(discriminator="kind")
]
"""The availability of one link."""


class _Compute(Document):
    """The computing unit of ``satellite``."""

    satellite: str


class ComputeAlwaysDoc(_Compute):
    """An HPC that can always compute, from 0 to the horizon."""

    kind: Literal["always"]


class ComputePeriodicDoc(_Periodic, _Compute):
    """Periodic computing windows, of which the first ``startup_s`` start the containers."""

    kind: Literal["periodic"]
    startup_s: float

    @model_validator(mode="after")
    def _starts_in_time(self) -> Self:
        if not 0 <= self.startup_s < self.duration_s:
            raise ValueError("startup_s must be at least 0 and shorter than duration_s")
        return self


class ComputeWindowsDoc(_Compute):
    """The computing windows listed: the usable time, after the containers have started."""

    kind: Literal["windows"]
    windows: list[WindowDoc]


type ComputeTimelineDoc = Annotated[
    ComputeAlwaysDoc | ComputePeriodicDoc | ComputeWindowsDoc,
    Field(discriminator="kind"),
]
"""The availability of the computing unit of one satellite."""


class TimelineDoc(FileDocument):
    """The availability of every link and every satellite of the constellation, each once.

    Attributes:
        links: One entry per link of the constellation.
        compute: One entry per satellite of the constellation.
    """

    links: list[LinkTimelineDoc]
    compute: list[ComputeTimelineDoc]
