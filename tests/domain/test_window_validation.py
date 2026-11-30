from __future__ import annotations

import pytest

from satedge_workflow_scheduler.common.intervals import TimeWindow, WindowSet
from satedge_workflow_scheduler.domain.errors import InstanceError
from satedge_workflow_scheduler.domain.network import (
    Arc,
    Network,
    Plane,
    WindowedAvailability,
)
from satedge_workflow_scheduler.domain.nodes import GroundStation, Satellite


def _link(windows: tuple[TimeWindow, ...], reverse: tuple[TimeWindow, ...]) -> Network:
    a = Satellite(
        "A",
        plmm_capacity=10.0,
        hpc_rate=1.0,
        hpc_memory_capacity=8.0,
        hpc_windows=WindowSet(),
    )
    b = Satellite(
        "B",
        plmm_capacity=10.0,
        hpc_rate=1.0,
        hpc_memory_capacity=8.0,
        hpc_windows=WindowSet(),
    )
    return Network(
        planes=(Plane(1, (a,), "A"), Plane(2, (b,), "B")),
        ground_station=GroundStation("G"),
        arcs=(
            Arc("A", "B", 1.0, 1.0, WindowedAvailability(WindowSet(windows))),
            Arc("B", "A", 1.0, 1.0, WindowedAvailability(WindowSet(reverse))),
        ),
    )


def test_the_two_directions_of_a_link_must_have_the_same_windows() -> None:
    forward = (TimeWindow(0.0, 10.0),)
    reverse = (TimeWindow(0.0, 12.0),)
    with pytest.raises(InstanceError, match="same availability"):
        _link(forward, reverse)


def test_a_link_with_the_same_windows_in_both_directions_is_accepted() -> None:
    windows = (TimeWindow(0.0, 10.0),)
    assert len(_link(windows, windows).arcs) == 2
