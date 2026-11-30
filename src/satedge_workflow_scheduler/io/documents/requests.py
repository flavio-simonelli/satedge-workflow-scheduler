"""Document of a requests file: the work to schedule."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from satedge_workflow_scheduler.io.documents.base import Document, FileDocument

type PriorityName = Literal["urgent", "non_urgent"]
"""The priority class of a request, as written in the file."""


class TaskDoc(Document):
    """One task of the pipeline of a request.

    Attributes:
        execution_s: Execution time on the HPC, without reading the input and writing the
            output.
        output_size_gb: Size of the data the task produces.
        memory_gb: Memory of the HPC the task needs: it runs only on a satellite whose HPC
            has at least this much.
    """

    execution_s: float
    output_size_gb: float
    memory_gb: float


class RequestDoc(Document):
    """A request: a pipeline of tasks on the raw data of an origin satellite.

    Attributes:
        id: Unique identifier.
        priority: Priority class.
        origin: Satellite that holds the raw data.
        release_s: Instant from which the raw data is available.
        deadline_s: Absolute deadline of the delivery of the output to the ground station.
        raw_size_gb: Size of the raw data.
        tasks: The pipeline, in execution order.
    """

    id: str
    priority: PriorityName
    origin: str
    release_s: float
    deadline_s: float
    raw_size_gb: float
    tasks: list[TaskDoc] = Field(min_length=1)


class RequestsDoc(FileDocument):
    """The requests, in FIFO order: the order breaks ties between requests of a class."""

    requests: list[RequestDoc]
