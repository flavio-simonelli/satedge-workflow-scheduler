"""The online state: the new plan reaches each satellite at its plan release.

Section 7 of the document, equations (30)–(31). The online state belongs to the instance, not to
a level. The committed requests are not in the model: what they still have to do is taken out of
the windows and put in the PLMMs as occupations of fixed interval (:class:`ModelData`). What is
left to the online blocks is the release of the plan:

- :class:`PlanReleaseTasksBlock`, at every level: the release (30) of the tasks;
- :class:`PlanReleaseTransfersBlock`, only where the transmissions are routed: the release (31)
  of the transmissions.

Where the plan never reaches a satellite (``b^plan = +∞``), the new requests do not use it: no
task runs there and no data leaves it. The ground station has no plan release.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from satedge_workflow_scheduler.solvers.milp.blocks.base import (
    BuildContext,
    ConstraintBlock,
)
from satedge_workflow_scheduler.solvers.milp.blocks.path import RoutingVariables
from satedge_workflow_scheduler.solvers.milp.blocks.store_and_forward import (
    TransmissionStarts,
)
from satedge_workflow_scheduler.solvers.milp.expr import LinExpr, Row


class PlanReleaseTasksBlock(ConstraintBlock):
    """The tasks start after the plan reaches their satellite (30)."""

    name = "plan release of the tasks"
    equations = "(30)"
    requires = frozenset({"t", "u"})

    def rows(self, ctx: BuildContext, aux: None) -> Iterator[Row]:
        data, variables = ctx.data, ctx.variables
        for i in data.tasks:
            reached = []
            for s in data.satellites:
                if math.isinf(data.plan_release(s)):
                    # the plan never reaches s: no new task runs there
                    yield (variables.x(i, s) == 0).named(f"unreached-task[{i},{s}]")
                else:
                    reached.append(s)
            # (30) t_i ≥ Σ_s b^plan_s x_{i,s}, on the satellites the plan reaches
            released = LinExpr.total(
                data.plan_release(s) * variables.x(i, s)
                for s in reached
                if data.plan_release(s) > 0
            )
            if released.terms:
                yield (LinExpr.var(variables.t(i)) >= released).named(
                    f"release-task[{i}]"
                )


class PlanReleaseTransfersBlock(ConstraintBlock):
    """The transmissions start after the plan reaches their tail (31)."""

    name = "plan release of the transmissions"
    equations = "(31)"
    requires = frozenset({"chi", "xi"})

    def rows(self, ctx: BuildContext, aux: None) -> Iterator[Row]:
        data = ctx.data
        routing = ctx.families.get(RoutingVariables)
        starts = ctx.families.get(TransmissionStarts)
        for a in data.data:
            for e in ctx.reductions.arcs(a):
                tail, _ = data.endpoints(e)
                if tail not in data.satellites:
                    continue  # the ground station has no plan release
                release = data.plan_release(tail)
                if math.isinf(release):
                    # the plan never reaches the tail: no new data leaves it
                    yield (routing.chi(a, e) == 0).named(f"unreached-arc[{a},{e}]")
                elif release > 0:
                    # (31) ξ_{a,e} ≥ b^plan_u χ_{a,e}
                    yield (
                        LinExpr.var(starts.xi(a, e)) - release * routing.chi(a, e) >= 0
                    ).named(f"release-transmission[{a},{e}]")
