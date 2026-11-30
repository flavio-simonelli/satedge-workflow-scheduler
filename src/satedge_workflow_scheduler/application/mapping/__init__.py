"""Translation between the documents of the files and the objects of the domain, the solver
configurations and the results.

:mod:`satedge_workflow_scheduler.io` knows only documents; this package is the only place that
knows both them and the rest of the scheduler.
"""

from satedge_workflow_scheduler.application.mapping.instance import (
    instance_document,
    instance_from_document,
)
from satedge_workflow_scheduler.application.mapping.online import (
    online_document,
    plan_release_from_document,
)
from satedge_workflow_scheduler.application.mapping.result import (
    deadline_from_document,
    result_document,
    solution_from_document,
)
from satedge_workflow_scheduler.application.mapping.schedule import (
    schedule_from_documents,
)
from satedge_workflow_scheduler.application.mapping.solver import (
    solver_config_from_document,
)

__all__ = [
    "deadline_from_document",
    "instance_document",
    "instance_from_document",
    "online_document",
    "plan_release_from_document",
    "result_document",
    "schedule_from_documents",
    "solution_from_document",
    "solver_config_from_document",
]
