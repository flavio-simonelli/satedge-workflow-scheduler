"""Document of a constellation file: the nodes and links of the network, without time."""

from __future__ import annotations

from pydantic import Field

from satedge_workflow_scheduler.io.documents.base import Document, FileDocument


class SatelliteDoc(Document):
    """A satellite: its memory and its computing unit.

    Attributes:
        id: Unique identifier of the node.
        plmm_capacity_gb: Net capacity of the PLMM for the data of the requests.
        hpc_rate_gbps: Rate at which the HPC reads its input from the PLMM and writes its
            output into it.
        hpc_memory_capacity_gb: Memory of the HPC: a task runs here only if it fits.
    """

    id: str
    plmm_capacity_gb: float
    hpc_rate_gbps: float
    hpc_memory_capacity_gb: float


class PlaneDoc(Document):
    """An orbital plane, with the satellite that is its communication node (COM)."""

    id: int
    com: str
    satellites: list[SatelliteDoc] = Field(min_length=1)


class LinkDoc(Document):
    """A link of the network, between ``a`` and ``b`` in either order.

    Its ends make what it is: between two satellites it carries data both ways; between a
    satellite and the ground station it carries data down only.

    Attributes:
        a: One end.
        b: The other end.
        capacity_gbps: Net capacity.
        latency_s: Propagation latency, error correction included.
    """

    a: str
    b: str
    capacity_gbps: float
    latency_s: float


class ConstellationDoc(FileDocument):
    """The nodes and links of the network. When they are available is in the timeline.

    Attributes:
        ground_station: Identifier of the ground station.
        planes: The orbital planes and their satellites.
        links: Every link of the network.
    """

    ground_station: str
    planes: list[PlaneDoc] = Field(min_length=1)
    links: list[LinkDoc]
