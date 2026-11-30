"""The instance of the next planning epoch, from the result of the current one."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from satedge_workflow_scheduler.application.errors import translate_errors
from satedge_workflow_scheduler.application.result import Result
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.requests import Request


@translate_errors
def next_epoch(
    instance: ProblemInstance,
    result: Result,
    *,
    now: float,
    new_requests: tuple[Request, ...] = (),
    plan_release: Mapping[str, float],
) -> ProblemInstance:
    """The instance of the next planning epoch, starting at ``now``.

    The accepted requests not yet delivered at ``now`` become committed: they keep their
    calendar from ``result``. The requests delivered before ``now`` and the rejected ones leave
    the instance. ``new_requests`` join it, and ``plan_release`` gives the plan release of the
    satellites in the next epoch.

    Raises:
        InvalidInputError: If the new requests repeat an identifier, or the plan release is
            invalid.
    """
    pending = frozenset(
        o.request_id
        for o in result.solution.outcomes
        if o.accepted and o.delivery_time is not None and o.delivery_time > now
    )
    kept = tuple(r for r in instance.requests if r.id in pending)
    return replace(
        instance,
        requests=(*kept, *new_requests),
        committed=result.solution.schedule.restricted_to(pending),
        plan_release=dict(plan_release),
    )
