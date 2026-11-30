"""Documents of the YAML and JSON files: the shape of each file, checked on reading."""

from satedge_workflow_scheduler.io.documents.base import (
    SCHEMA_VERSION,
    check_schema_version,
)
from satedge_workflow_scheduler.io.documents.contact import (
    ContactLinkDoc,
    ContactPlanDoc,
)
from satedge_workflow_scheduler.io.documents.instance import (
    InstanceDoc,
    PriorityClassDoc,
    PriorityName,
    RequestDoc,
    TaskDoc,
)
from satedge_workflow_scheduler.io.documents.online import CommittedDoc, OnlineDoc
from satedge_workflow_scheduler.io.documents.result import (
    ObjectiveDoc,
    RequestResultDoc,
    ResultDoc,
    StatisticsDoc,
    ViolationDoc,
)
from satedge_workflow_scheduler.io.documents.schedule import ExecutionDoc, TransferDoc
from satedge_workflow_scheduler.io.documents.solver import (
    LimitsDoc,
    MilpDoc,
    SequentialSettingsDoc,
    SolverDoc,
    StrengtheningDoc,
)
from satedge_workflow_scheduler.io.documents.topology import (
    ExplicitTopologyDoc,
    LinkDoc,
    LinkParamsDoc,
    PeriodicHpcDoc,
    PlaneDoc,
    RingTopologyDoc,
    SatelliteDoc,
    TopologyDoc,
    WindowDoc,
)

__all__ = [
    "SCHEMA_VERSION",
    "CommittedDoc",
    "ContactLinkDoc",
    "ContactPlanDoc",
    "ExecutionDoc",
    "ExplicitTopologyDoc",
    "InstanceDoc",
    "LimitsDoc",
    "LinkDoc",
    "LinkParamsDoc",
    "MilpDoc",
    "ObjectiveDoc",
    "OnlineDoc",
    "PeriodicHpcDoc",
    "PlaneDoc",
    "PriorityClassDoc",
    "PriorityName",
    "RequestDoc",
    "RequestResultDoc",
    "ResultDoc",
    "RingTopologyDoc",
    "SatelliteDoc",
    "SequentialSettingsDoc",
    "SolverDoc",
    "StatisticsDoc",
    "StrengtheningDoc",
    "TaskDoc",
    "TopologyDoc",
    "TransferDoc",
    "ViolationDoc",
    "WindowDoc",
    "check_schema_version",
]
