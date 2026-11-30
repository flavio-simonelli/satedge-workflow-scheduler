"""The problem instance: network, requests and the parameters that connect them."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

from satedge_workflow_scheduler.common.intervals import TimeWindow, WindowSet
from satedge_workflow_scheduler.domain.errors import InstanceError
from satedge_workflow_scheduler.domain.network import Arc, Network
from satedge_workflow_scheduler.domain.nodes import NodeId
from satedge_workflow_scheduler.domain.requests import Request
from satedge_workflow_scheduler.domain.solution import Schedule


@dataclass(frozen=True)
class ProblemInstance:
    """A complete scheduling instance, offline or of one planning epoch.

    Attributes:
        network: Orbital planes, ground station and arcs with their availability.
        requests: The requests. Their order defines the FIFO tie-break between requests of
            the same priority class.
        horizon: Scheduling horizon ``H`` in seconds: the latest instant an output can reach
            the ground station. It is the limit of the soft deadline and it is independent of
            the request deadlines.
        plan_release: Plan release ``b^plan_s`` of each satellite, in seconds: the instant at
            which the new plan reaches it, before which no new task or transmission can start
            there. ``math.inf`` means that the plan does not reach the satellite. Every
            satellite of the network must be listed.
        committed: Committed calendar: what an earlier plan has fixed and is still to happen,
            from time 0 on. The requests that appear in it are the committed ones; only their
            future executions and transfers are given, the past is not.
        name: Optional name of the instance.
    """

    network: Network
    requests: tuple[Request, ...]
    horizon: float
    plan_release: Mapping[NodeId, float]
    committed: Schedule = field(default_factory=Schedule)
    name: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.horizon) and self.horizon > 0):
            raise InstanceError(f"horizon must be finite and > 0, got {self.horizon}")

        seen: set[str] = set()
        for request in self.requests:
            if request.id in seen:
                raise InstanceError(f"duplicate request id {request.id!r}")
            seen.add(request.id)

            if not self.network.is_satellite(request.origin):
                raise InstanceError(
                    f"request {request.id}: origin {request.origin!r} is not a satellite"
                )

        # read-only copy: the caller's dict can change without affecting the instance
        object.__setattr__(
            self, "plan_release", MappingProxyType(dict(self.plan_release))
        )
        for node, release in self.plan_release.items():
            if not self.network.is_satellite(node):
                raise InstanceError(
                    f"plan release of {node!r}, which is not a satellite"
                )
            if math.isnan(release) or release < 0:
                raise InstanceError(
                    f"plan release of {node!r} must be >= 0 or inf, got {release}"
                )
        missing = [s for s in self.network.satellite_ids if s not in self.plan_release]
        if missing:
            raise InstanceError(f"plan release missing for satellites {missing}")

        self._check_committed()

    def _check_committed(self) -> None:
        ids = {r.id for r in self.requests}
        for request_id in self.committed.request_ids:
            if request_id not in ids:
                raise InstanceError(
                    f"committed calendar refers to unknown request {request_id!r}"
                )

    def free_hpc_windows(self, satellite: NodeId) -> WindowSet:
        """The computing windows of ``satellite`` that the committed calendar leaves free: its
        windows without the committed executions on it."""
        free = self._free_hpc.get(satellite)
        return self.network.satellite(satellite).hpc_windows if free is None else free

    def free_transmission_windows(self, arc: Arc) -> WindowSet | None:
        """The transmission windows of ``arc`` that the committed calendar leaves free, or
        ``None`` if the arc is always available and free.

        They are its transmission windows (:attr:`Arc.transmission_windows`) without the
        committed transmissions on it. An arc always available that carries a committed
        transmission has the windows of ``[0, horizon]`` left free by it.
        """
        return self._free_arcs.get((arc.source, arc.target), arc.transmission_windows)

    @cached_property
    def _free_hpc(self) -> dict[NodeId, WindowSet]:
        taken: defaultdict[NodeId, list[TimeWindow]] = defaultdict(list)
        for e in self.committed.executions:
            taken[e.satellite].append(TimeWindow(e.start, e.end))
        return {
            s: self.network.satellite(s).hpc_windows.without(intervals)
            for s, intervals in taken.items()
        }

    @cached_property
    def _free_arcs(self) -> dict[tuple[NodeId, NodeId], WindowSet]:
        taken: defaultdict[tuple[NodeId, NodeId], list[TimeWindow]] = defaultdict(list)
        for t in self.committed.transfers:
            taken[(t.source, t.target)].append(TimeWindow(t.start, t.end))
        result: dict[tuple[NodeId, NodeId], WindowSet] = {}
        for key, intervals in taken.items():
            arc = self.network.arcs[self.network.arc_index[key]]
            windows = arc.transmission_windows
            if windows is None:
                windows = WindowSet((TimeWindow(0.0, self.horizon),))
            result[key] = windows.without(intervals)
        return result

    def release_of(self, satellite: NodeId) -> float:
        """Plan release of ``satellite``; every satellite is listed (checked at construction)."""
        return self.plan_release[satellite]

    def is_committed(self, request_id: str) -> bool:
        """Whether the request appears in the committed calendar."""
        return request_id in self.committed.request_ids

    @property
    def committed_requests(self) -> tuple[Request, ...]:
        """The committed requests, in instance order."""
        committed = self.committed.request_ids
        return tuple(r for r in self.requests if r.id in committed)

    @property
    def new_requests(self) -> tuple[Request, ...]:
        """The requests still to plan, in instance order."""
        committed = self.committed.request_ids
        return tuple(r for r in self.requests if r.id not in committed)

    def request(self, request_id: str) -> Request:
        """Return the request with identifier ``request_id``."""
        for request in self.requests:
            if request.id == request_id:
                return request
        raise InstanceError(f"unknown request {request_id!r}")
