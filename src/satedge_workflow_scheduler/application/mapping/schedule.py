"""Translation between calendar documents and the schedule of the domain."""

from __future__ import annotations

from collections.abc import Iterable

from satedge_workflow_scheduler.domain.solution import Schedule, TaskExecution, Transfer
from satedge_workflow_scheduler.io.documents import ExecutionDoc, TransferDoc


def schedule_from_documents(
    executions: Iterable[ExecutionDoc], transfers: Iterable[TransferDoc]
) -> Schedule:
    """The calendar described by execution and transfer documents.

    Raises:
        InstanceError: If the domain rejects an execution or a transfer.
    """
    return Schedule(
        executions=tuple(
            TaskExecution(
                request_id=e.request,
                task_index=e.task,
                satellite=e.satellite,
                start=e.start_s,
                end=e.end_s,
            )
            for e in executions
        ),
        transfers=tuple(
            Transfer(
                request_id=t.request,
                data_index=t.data,
                source=t.source,
                target=t.target,
                start=t.start_s,
                end=t.end_s,
            )
            for t in transfers
        ),
    )


def execution_documents(schedule: Schedule) -> list[ExecutionDoc]:
    """The documents of the task executions of ``schedule``."""
    return [
        ExecutionDoc(
            request=e.request_id,
            task=e.task_index,
            satellite=e.satellite,
            start_s=e.start,
            end_s=e.end,
        )
        for e in schedule.executions
    ]


def transfer_documents(schedule: Schedule) -> list[TransferDoc]:
    """The documents of the data transfers of ``schedule``."""
    return [
        TransferDoc(
            request=t.request_id,
            data=t.data_index,
            source=t.source,
            target=t.target,
            start_s=t.start,
            end_s=t.end,
        )
        for t in schedule.transfers
    ]
