"""The explicit form of an instance document: everything the file leaves implicit, written out."""

from __future__ import annotations

from satedge_workflow_scheduler.io.documents import (
    ExplicitTopologyDoc,
    InstanceDoc,
    RequestDoc,
)
from satedge_workflow_scheduler.io.errors import DocumentError
from satedge_workflow_scheduler.io.normalize.ring import expand_ring


def explicit_document(doc: InstanceDoc) -> InstanceDoc:
    """The instance document with its deadlines, its horizon and its topology written out.

    A request without ``deadline_s`` gets the default delay of its priority class. Without
    ``horizon_s`` the horizon is the latest deadline. A ring constellation is expanded into
    explicit planes and links, with the computing windows up to the horizon. An explicit
    document is returned equal.

    Raises:
        DocumentError: If a request has no deadline and its priority class has no default delay,
            the horizon is missing in an instance without requests, or the ring cannot be expanded.
    """
    requests = [_with_deadline(doc, r) for r in doc.requests]
    horizon = _horizon(doc, requests)
    topology = doc.topology
    if not isinstance(topology, ExplicitTopologyDoc):
        planes, links = expand_ring(
            topology, doc.ground_station, horizon, doc.hpc_rate_gbps
        )
        topology = ExplicitTopologyDoc(kind="explicit", planes=planes, links=links)
    return doc.model_copy(
        update={"requests": requests, "horizon_s": horizon, "topology": topology}
    )


def explicit_topology(doc: InstanceDoc) -> ExplicitTopologyDoc:
    """The topology of ``doc``, which must be explicit.

    Raises:
        DocumentError: If the topology is a ring, not yet expanded.
    """
    topology = doc.topology
    if not isinstance(topology, ExplicitTopologyDoc):
        raise DocumentError("the topology is not explicit: expand it first")
    return topology


def _with_deadline(doc: InstanceDoc, req: RequestDoc) -> RequestDoc:
    if req.deadline_s is not None:
        return req
    delay = doc.priority_classes.get(req.priority)
    if delay is None:
        raise DocumentError(
            f"request {req.id}: no default delivery delay for {req.priority!r}, "
            "and no deadline_s"
        )
    return req.model_copy(update={"deadline_s": req.release_s + delay.max_delivery_s})


def _horizon(doc: InstanceDoc, requests: list[RequestDoc]) -> float:
    if doc.horizon_s is not None:
        return doc.horizon_s
    deadlines = [r.deadline_s for r in requests if r.deadline_s is not None]
    if not deadlines:
        raise DocumentError("horizon_s is required when the instance has no requests")
    return max(deadlines)
