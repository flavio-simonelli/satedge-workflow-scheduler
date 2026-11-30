"""Translation between an instance document and the instance of the domain.

An instance is read from its explicit document, where the deadlines, the horizon and the
topology are written out; it is written as an explicit document, so the file needs no contact
plan to be read back.
"""

from __future__ import annotations

import math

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
from satedge_workflow_scheduler.domain.nodes import GroundStation, Satellite
from satedge_workflow_scheduler.domain.requests import Priority, Request, Task
from satedge_workflow_scheduler.io import (
    DocumentError,
    explicit_document,
    explicit_topology,
)
from satedge_workflow_scheduler.io.documents import (
    SCHEMA_VERSION,
    ExplicitTopologyDoc,
    InstanceDoc,
    LinkDoc,
    PlaneDoc,
    RequestDoc,
    SatelliteDoc,
    TaskDoc,
    WindowDoc,
)


def instance_from_document(doc: InstanceDoc) -> ProblemInstance:
    """The instance described by ``doc``, made explicit first.

    Raises:
        DocumentError: If the document cannot be made explicit, or a windowed link has no
            windows.
        InstanceError, TimeWindowError: If the domain rejects the data.
    """
    explicit = explicit_document(doc)
    topology = explicit_topology(explicit)
    network = Network(
        planes=tuple(_plane(p, explicit.hpc_rate_gbps) for p in topology.planes),
        ground_station=GroundStation(explicit.ground_station),
        arcs=_arcs(topology.links, explicit.ground_station),
    )
    assert explicit.horizon_s is not None
    return ProblemInstance(
        network=network,
        requests=tuple(_request(r) for r in explicit.requests),
        horizon=explicit.horizon_s,
        plan_release=_plan_release(explicit, network),
        name=explicit.name,
    )


def instance_document(instance: ProblemInstance) -> InstanceDoc:
    """The explicit document of ``instance``.

    Raises:
        DocumentError: If two opposite arcs of a link differ, which the format cannot express.
    """
    network = instance.network
    planes = [
        PlaneDoc(
            id=plane.id,
            com=plane.com,
            satellites=[_satellite_document(s) for s in plane.satellites],
        )
        for plane in network.planes
    ]
    return InstanceDoc(
        schema_version=SCHEMA_VERSION,
        name=instance.name,
        ground_station=network.ground_station.id,
        horizon_s=instance.horizon,
        topology=ExplicitTopologyDoc(
            kind="explicit", planes=planes, links=_link_documents(network.arcs)
        ),
        requests=[_request_document(r) for r in instance.requests],
        plan_release_s=plan_release_document(instance),
    )


def plan_release_document(instance: ProblemInstance) -> dict[str, float | None]:
    """The plan release of ``instance`` as written in a file: ``None`` for never."""
    return {
        node: None if math.isinf(value) else value
        for node, value in instance.plan_release.items()
    }


def _plane(plane: PlaneDoc, default_rate: float) -> Plane:
    return Plane(
        id=plane.id,
        satellites=tuple(_satellite(s, default_rate) for s in plane.satellites),
        com=plane.com,
    )


def _satellite(sat: SatelliteDoc, default_rate: float) -> Satellite:
    rate = sat.hpc_rate_gbps if sat.hpc_rate_gbps is not None else default_rate
    return Satellite(
        id=sat.id,
        plmm_capacity=sat.plmm_capacity_gb,
        hpc_rate=rate,
        hpc_windows=_windows(sat.hpc_windows),
    )


def _windows(windows: list[WindowDoc]) -> WindowSet:
    return WindowSet(tuple(TimeWindow(w.start_s, w.end_s) for w in windows))


def _arcs(links: list[LinkDoc], ground: str) -> tuple[Arc, ...]:
    arcs: list[Arc] = []
    for link in links:
        availability = _availability(link)
        for source, target in _directions(link, ground):
            arcs.append(
                Arc(
                    source=source,
                    target=target,
                    capacity=link.capacity_gbps,
                    latency=link.latency_s,
                    availability=availability,
                )
            )
    return tuple(arcs)


def _directions(link: LinkDoc, ground: str) -> list[tuple[str, str]]:
    """The arcs of a link: two opposite arcs between satellites, one arc towards the ground."""
    if link.a == ground and link.b == ground:
        raise DocumentError(f"link from {ground} to itself")
    if ground == link.a:
        return [(link.b, link.a)]
    if ground == link.b:
        return [(link.a, link.b)]
    return [(link.a, link.b), (link.b, link.a)]


def _availability(link: LinkDoc) -> Availability:
    if link.windows is not None:
        return WindowedAvailability(_windows(link.windows))
    if link.windowed:
        raise DocumentError(
            f"link {link.a}-{link.b} is windowed: its windows come from the contact plan"
        )
    return AlwaysAvailable()


def _request(req: RequestDoc) -> Request:
    assert req.deadline_s is not None
    return Request(
        id=req.id,
        priority=Priority(req.priority),
        origin=req.origin,
        release=req.release_s,
        deadline=req.deadline_s,
        raw_size=req.raw_size_gb,
        tasks=tuple(
            Task(execution_time=t.execution_s, output_size=t.output_size_gb)
            for t in req.tasks
        ),
    )


def _plan_release(doc: InstanceDoc, network: Network) -> dict[str, float]:
    release: dict[str, float] = {s.id: 0.0 for s in network.satellites}
    for node, value in doc.plan_release_s.items():
        release[node] = math.inf if value is None else value
    return release


def _satellite_document(sat: Satellite) -> SatelliteDoc:
    return SatelliteDoc(
        id=sat.id,
        plmm_capacity_gb=sat.plmm_capacity,
        hpc_rate_gbps=sat.hpc_rate,
        hpc_windows=[
            WindowDoc(start_s=w.start, end_s=w.end) for w in sat.hpc_windows.windows
        ],
    )


def _link_documents(arcs: tuple[Arc, ...]) -> list[LinkDoc]:
    """One link per pair of nodes: opposite arcs are one link, and an arc to ground is one too."""
    groups: dict[frozenset[str], list[Arc]] = {}
    for arc in arcs:
        groups.setdefault(frozenset((arc.source, arc.target)), []).append(arc)
    links = []
    for group in groups.values():
        first = group[0]
        for other in group[1:]:
            if (
                other.capacity != first.capacity
                or other.latency != first.latency
                or _window_documents(other.availability)
                != _window_documents(first.availability)
            ):
                raise DocumentError(
                    f"arcs {first.source}-{first.target} and {other.source}-{other.target} "
                    "differ: the file format writes one link for both directions"
                )
        links.append(
            LinkDoc(
                a=first.source,
                b=first.target,
                capacity_gbps=first.capacity,
                latency_s=first.latency,
                windows=_window_documents(first.availability),
            )
        )
    return links


def _window_documents(availability: Availability) -> list[WindowDoc] | None:
    if isinstance(availability, AlwaysAvailable):
        return None
    return [
        WindowDoc(start_s=w.start, end_s=w.end) for w in availability.windows.windows
    ]


def _request_document(request: Request) -> RequestDoc:
    return RequestDoc(
        id=request.id,
        priority=request.priority.value,
        origin=request.origin,
        release_s=request.release,
        deadline_s=request.deadline,
        raw_size_gb=request.raw_size,
        tasks=[
            TaskDoc(execution_s=t.execution_time, output_size_gb=t.output_size)
            for t in request.tasks
        ],
    )
