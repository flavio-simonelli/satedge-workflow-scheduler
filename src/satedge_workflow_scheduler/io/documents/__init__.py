"""Documents of the files: the shape of each file, checked on reading.

A problem is described by a scenario file and the four files it names: the constellation, its
timeline, the requests and the epoch. The solver and the result files stand on their own.
"""

from satedge_workflow_scheduler.io.documents.base import (
    SCHEMA_VERSION,
    Document,
    FileDocument,
    check_schema_version,
)
from satedge_workflow_scheduler.io.documents.constellation import (
    ConstellationDoc,
    LinkDoc,
    PlaneDoc,
    SatelliteDoc,
)
from satedge_workflow_scheduler.io.documents.epoch import CommittedDoc, EpochDoc
from satedge_workflow_scheduler.io.documents.requests import (
    PriorityName,
    RequestDoc,
    RequestsDoc,
    TaskDoc,
)
from satedge_workflow_scheduler.io.documents.result import (
    ObjectiveDoc,
    RequestResultDoc,
    ResultDoc,
    StatisticsDoc,
    ViolationDoc,
)
from satedge_workflow_scheduler.io.documents.scenario import ScenarioDoc
from satedge_workflow_scheduler.io.documents.schedule import ExecutionDoc, TransferDoc
from satedge_workflow_scheduler.io.documents.solver import (
    LimitsDoc,
    MilpDoc,
    SequentialSettingsDoc,
    SolverDoc,
    StrengtheningDoc,
)
from satedge_workflow_scheduler.io.documents.timeline import (
    ComputeAlwaysDoc,
    ComputePeriodicDoc,
    ComputeTimelineDoc,
    ComputeWindowsDoc,
    LinkAlwaysDoc,
    LinkPeriodicDoc,
    LinkTimelineDoc,
    LinkWindowsDoc,
    TimelineDoc,
    WindowDoc,
)

__all__ = [
    "SCHEMA_VERSION",
    "CommittedDoc",
    "ComputeAlwaysDoc",
    "ComputePeriodicDoc",
    "ComputeTimelineDoc",
    "ComputeWindowsDoc",
    "ConstellationDoc",
    "Document",
    "EpochDoc",
    "ExecutionDoc",
    "FileDocument",
    "LimitsDoc",
    "LinkAlwaysDoc",
    "LinkDoc",
    "LinkPeriodicDoc",
    "LinkTimelineDoc",
    "LinkWindowsDoc",
    "MilpDoc",
    "ObjectiveDoc",
    "PlaneDoc",
    "PriorityName",
    "RequestDoc",
    "RequestResultDoc",
    "RequestsDoc",
    "ResultDoc",
    "SatelliteDoc",
    "ScenarioDoc",
    "SequentialSettingsDoc",
    "SolverDoc",
    "StatisticsDoc",
    "StrengtheningDoc",
    "TaskDoc",
    "TimelineDoc",
    "TransferDoc",
    "ViolationDoc",
    "WindowDoc",
    "check_schema_version",
]
