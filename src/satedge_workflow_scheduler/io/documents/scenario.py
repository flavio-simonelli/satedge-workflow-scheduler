"""Document of a scenario file: the files that together describe one problem."""

from __future__ import annotations

from satedge_workflow_scheduler.io.documents.base import FileDocument


class ScenarioDoc(FileDocument):
    """The index of a problem: one file for each part, by path relative to this file.

    Attributes:
        name: Name of the scenario; empty means the name of the file.
        constellation: The nodes and links of the network.
        timeline: When each link and each computing unit is available.
        requests: The requests to schedule.
        epoch: The planning epoch: horizon, plan release and committed calendar.
    """

    name: str = ""
    constellation: str
    timeline: str
    requests: str
    epoch: str
