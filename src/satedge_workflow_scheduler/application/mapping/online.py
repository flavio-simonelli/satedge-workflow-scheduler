"""Translation between an epoch-state document and the state of a planning epoch."""

from __future__ import annotations

import math

from satedge_workflow_scheduler.application.mapping.instance import (
    plan_release_document,
)
from satedge_workflow_scheduler.application.mapping.schedule import (
    execution_documents,
    transfer_documents,
)
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.nodes import NodeId
from satedge_workflow_scheduler.io.documents import (
    SCHEMA_VERSION,
    CommittedDoc,
    OnlineDoc,
)


def plan_release_from_document(doc: OnlineDoc) -> dict[NodeId, float]:
    """The plan release of the satellites that ``doc`` lists; ``None`` in the file is never."""
    return {
        node: math.inf if value is None else value
        for node, value in doc.plan_release_s.items()
    }


def online_document(instance: ProblemInstance) -> OnlineDoc:
    """The epoch state of ``instance``: its plan release and its committed calendar, inline."""
    return OnlineDoc(
        schema_version=SCHEMA_VERSION,
        plan_release_s=plan_release_document(instance),
        committed=CommittedDoc(
            executions=execution_documents(instance.committed),
            transfers=transfer_documents(instance.committed),
        ),
    )
