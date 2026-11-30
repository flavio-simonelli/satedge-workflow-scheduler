"""Translation between the documents of a scenario and the instance of the domain.

The constellation gives the nodes and links, the timeline when they are available, the requests
the work, and the epoch the horizon and the plan release. The committed calendar of the epoch is
added by the caller, which may have to read it from a result file.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from satedge_workflow_scheduler.application.mapping.schedule import (
    execution_documents,
    transfer_documents,
)
from satedge_workflow_scheduler.common.intervals import TimeWindow, WindowSet
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.network import (
    AlwaysAvailable,
    Arc,
    Availability,
    Network,
    Plane,
    WindowedAvailability,
)
from satedge_workflow_scheduler.domain.nodes import GroundStation, NodeId, Satellite
from satedge_workflow_scheduler.domain.requests import Priority, Request, Task
from satedge_workflow_scheduler.io import DocumentError
from satedge_workflow_scheduler.io.documents import (
    CommittedDoc,
    ComputeAlwaysDoc,
    ComputeTimelineDoc,
    ComputeWindowsDoc,
    ConstellationDoc,
    EpochDoc,
    LinkAlwaysDoc,
    LinkDoc,
    LinkTimelineDoc,
    LinkWindowsDoc,
    PlaneDoc,
    RequestDoc,
    RequestsDoc,
    SatelliteDoc,
    TaskDoc,
    TimelineDoc,
    WindowDoc,
)


@dataclass(frozen=True)
class ScenarioDocuments:
    """The four documents that describe a problem, as a scenario names them."""

    constellation: ConstellationDoc
    timeline: TimelineDoc
    requests: RequestsDoc
    epoch: EpochDoc


def instance_from_documents(name: str, docs: ScenarioDocuments) -> ProblemInstance:
    """The instance described by ``docs``, without the committed calendar of the epoch.

    The timeline must be explicit: no periodic entry, and checked against the constellation
    (see :func:`satedge_workflow_scheduler.io.explicit_timeline`).

    Raises:
        DocumentError: If a link does not join two satellites or a satellite and the ground
            station, or the timeline is not explicit.
        InstanceError, TimeWindowError: If the domain rejects the data.
    """
    constellation = docs.constellation
    horizon = docs.epoch.horizon_s
    links = {_pair(e.a, e.b): e for e in docs.timeline.links}
    compute = {e.satellite: e for e in docs.timeline.compute}
    satellites = {s.id for plane in constellation.planes for s in plane.satellites}
    ground = constellation.ground_station
    network = Network(
        planes=tuple(_plane(p, compute, horizon) for p in constellation.planes),
        ground_station=GroundStation(ground),
        arcs=tuple(
            arc
            for link in constellation.links
            for arc in _arcs(link, links[_pair(link.a, link.b)], satellites, ground)
        ),
    )
    return ProblemInstance(
        network=network,
        requests=tuple(_request(r) for r in docs.requests.requests),
        horizon=horizon,
        plan_release=_plan_release(docs.epoch, network),
        name=name,
    )


def scenario_documents(instance: ProblemInstance) -> ScenarioDocuments:
    """The documents of ``instance``: its timeline explicit, its committed calendar inline.

    Raises:
        DocumentError: If the two directions of a link differ in capacity or latency, which
            the format cannot express.
    """
    network = instance.network
    groups = _links_of(network.arcs)
    return ScenarioDocuments(
        constellation=ConstellationDoc(
            ground_station=network.ground_station.id,
            planes=[
                PlaneDoc(
                    id=plane.id,
                    com=plane.com,
                    satellites=[_satellite_document(s) for s in plane.satellites],
                )
                for plane in network.planes
            ],
            links=[_link_document(arcs) for arcs in groups],
        ),
        timeline=TimelineDoc(
            links=[_link_timeline_document(arcs[0]) for arcs in groups],
            compute=[
                ComputeWindowsDoc(
                    satellite=s.id,
                    kind="windows",
                    windows=_window_documents(s.hpc_windows),
                )
                for s in network.satellites
            ],
        ),
        requests=RequestsDoc(
            requests=[_request_document(r) for r in instance.requests]
        ),
        epoch=EpochDoc(
            horizon_s=instance.horizon,
            plan_release_s={
                node: None if math.isinf(value) else value
                for node, value in instance.plan_release.items()
            },
            committed=CommittedDoc(
                executions=execution_documents(instance.committed),
                transfers=transfer_documents(instance.committed),
            ),
        ),
    )


def _pair(a: str, b: str) -> frozenset[str]:
    return frozenset((a, b))


def _plane(
    plane: PlaneDoc, compute: Mapping[str, ComputeTimelineDoc], horizon: float
) -> Plane:
    return Plane(
        id=plane.id,
        satellites=tuple(
            Satellite(
                id=s.id,
                plmm_capacity=s.plmm_capacity_gb,
                hpc_rate=s.hpc_rate_gbps,
                hpc_memory_capacity=s.hpc_memory_capacity_gb,
                hpc_windows=_compute_windows(compute[s.id], horizon),
            )
            for s in plane.satellites
        ),
        com=plane.com,
    )


def _compute_windows(entry: ComputeTimelineDoc, horizon: float) -> WindowSet:
    if isinstance(entry, ComputeAlwaysDoc):
        return WindowSet((TimeWindow(0.0, horizon),))
    if isinstance(entry, ComputeWindowsDoc):
        return _windows(entry.windows)
    raise DocumentError(
        f"satellite {entry.satellite}: the timeline is not explicit: expand it first"
    )


def _arcs(
    link: LinkDoc, timeline: LinkTimelineDoc, satellites: set[str], ground: str
) -> tuple[Arc, ...]:
    """The arcs of a link: both directions between two satellites, only the one down between
    a satellite and the ground station."""
    name = f"link {link.a}-{link.b}"
    for node in (link.a, link.b):
        if node not in satellites and node != ground:
            raise DocumentError(f"{name}: {node} is not a node of the constellation")
    if link.a in satellites and link.b in satellites:
        directions = [(link.a, link.b), (link.b, link.a)]
    elif link.a in satellites:
        directions = [(link.a, link.b)]
    elif link.b in satellites:
        directions = [(link.b, link.a)]
    else:
        raise DocumentError(f"{name} joins the ground station to itself")
    availability = _link_availability(timeline, name)
    return tuple(
        Arc(
            source=source,
            target=target,
            capacity=link.capacity_gbps,
            latency=link.latency_s,
            availability=availability,
        )
        for source, target in directions
    )


def _link_availability(entry: LinkTimelineDoc, name: str) -> Availability:
    if isinstance(entry, LinkAlwaysDoc):
        return AlwaysAvailable()
    if isinstance(entry, LinkWindowsDoc):
        return WindowedAvailability(_windows(entry.windows))
    raise DocumentError(f"{name}: the timeline is not explicit: expand it first")


def _windows(windows: Iterable[WindowDoc]) -> WindowSet:
    return WindowSet(tuple(TimeWindow(w.start_s, w.end_s) for w in windows))


def _request(req: RequestDoc) -> Request:
    return Request(
        id=req.id,
        priority=Priority(req.priority),
        origin=req.origin,
        release=req.release_s,
        deadline=req.deadline_s,
        raw_size=req.raw_size_gb,
        tasks=tuple(
            Task(
                execution_time=t.execution_s,
                output_size=t.output_size_gb,
                memory=t.memory_gb,
            )
            for t in req.tasks
        ),
    )


def _plan_release(epoch: EpochDoc, network: Network) -> dict[NodeId, float]:
    release: dict[NodeId, float] = {s.id: 0.0 for s in network.satellites}
    for node, value in epoch.plan_release_s.items():
        release[node] = math.inf if value is None else value
    return release


def _links_of(arcs: Iterable[Arc]) -> list[list[Arc]]:
    """The arcs grouped by link: the two directions between satellites, the single arc down."""
    groups: dict[frozenset[str], list[Arc]] = {}
    for arc in arcs:
        groups.setdefault(_pair(arc.source, arc.target), []).append(arc)
    return list(groups.values())


def _link_document(arcs: list[Arc]) -> LinkDoc:
    first = arcs[0]
    for other in arcs[1:]:
        if other.capacity != first.capacity or other.latency != first.latency:
            raise DocumentError(
                f"arcs {first.name} and {other.name} differ: the file format writes one "
                "link for both directions"
            )
    return LinkDoc(
        a=first.source,
        b=first.target,
        capacity_gbps=first.capacity,
        latency_s=first.latency,
    )


def _link_timeline_document(arc: Arc) -> LinkTimelineDoc:
    if isinstance(arc.availability, AlwaysAvailable):
        return LinkAlwaysDoc(a=arc.source, b=arc.target, kind="always")
    return LinkWindowsDoc(
        a=arc.source,
        b=arc.target,
        kind="windows",
        windows=_window_documents(arc.availability.windows),
    )


def _window_documents(windows: WindowSet) -> list[WindowDoc]:
    return [WindowDoc(start_s=w.start, end_s=w.end) for w in windows]


def _satellite_document(sat: Satellite) -> SatelliteDoc:
    return SatelliteDoc(
        id=sat.id,
        plmm_capacity_gb=sat.plmm_capacity,
        hpc_rate_gbps=sat.hpc_rate,
        hpc_memory_capacity_gb=sat.hpc_memory_capacity,
    )


def _request_document(request: Request) -> RequestDoc:
    return RequestDoc(
        id=request.id,
        priority=request.priority.value,
        origin=request.origin,
        release_s=request.release,
        deadline_s=request.deadline,
        raw_size_gb=request.raw_size,
        tasks=[
            TaskDoc(
                execution_s=t.execution_time,
                output_size_gb=t.output_size,
                memory_gb=t.memory,
            )
            for t in request.tasks
        ],
    )
