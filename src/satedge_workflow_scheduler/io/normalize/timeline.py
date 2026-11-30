"""The explicit form of a timeline: checked against its constellation, with every periodic
pattern written out as windows up to the horizon."""

from __future__ import annotations

import math
from collections.abc import Iterable

from satedge_workflow_scheduler.io.documents import (
    ComputePeriodicDoc,
    ComputeTimelineDoc,
    ComputeWindowsDoc,
    ConstellationDoc,
    LinkPeriodicDoc,
    LinkTimelineDoc,
    LinkWindowsDoc,
    TimelineDoc,
    WindowDoc,
)
from satedge_workflow_scheduler.io.errors import DocumentError


def explicit_timeline(
    timeline: TimelineDoc, constellation: ConstellationDoc, horizon: float
) -> TimelineDoc:
    """The timeline with each periodic entry replaced by an entry of kind ``windows``, with its
    windows in ``[0, horizon]``.

    A periodic window is cut at 0 and at the horizon; a computing window also loses its
    start-up time. Entries of kind ``always`` and ``windows`` are kept as they are.

    Raises:
        DocumentError: If the timeline does not give the availability of every link and every
            satellite of the constellation exactly once, or names one that does not exist.
    """
    _check_links(timeline.links, constellation)
    _check_satellites(timeline.compute, constellation)
    links = [_explicit_link(entry, horizon) for entry in timeline.links]
    compute = [_explicit_compute(entry, horizon) for entry in timeline.compute]
    return timeline.model_copy(update={"links": links, "compute": compute})


def _explicit_link(entry: LinkTimelineDoc, horizon: float) -> LinkTimelineDoc:
    if not isinstance(entry, LinkPeriodicDoc):
        return entry
    windows = _repeat(entry, 0.0, horizon)
    return LinkWindowsDoc(a=entry.a, b=entry.b, kind="windows", windows=windows)


def _explicit_compute(entry: ComputeTimelineDoc, horizon: float) -> ComputeTimelineDoc:
    if not isinstance(entry, ComputePeriodicDoc):
        return entry
    windows = _repeat(entry, entry.startup_s, horizon)
    return ComputeWindowsDoc(satellite=entry.satellite, kind="windows", windows=windows)


def _repeat(
    pattern: LinkPeriodicDoc | ComputePeriodicDoc, startup: float, horizon: float
) -> list[WindowDoc]:
    """The windows of ``pattern`` that overlap ``[0, horizon]``, cut to it, each without its
    first ``startup`` seconds."""
    first = math.ceil((-pattern.phase_s - pattern.duration_s) / pattern.period_s)
    last = math.floor((horizon - pattern.phase_s) / pattern.period_s)
    windows = []
    for k in range(first, last + 1):
        start = pattern.phase_s + k * pattern.period_s
        usable_start = max(start + startup, 0.0)
        usable_end = min(start + pattern.duration_s, horizon)
        if usable_end > usable_start:
            windows.append(WindowDoc(start_s=usable_start, end_s=usable_end))
    return windows


def _check_links(entries: Iterable[LinkTimelineDoc], doc: ConstellationDoc) -> None:
    links = _unique(
        (_link_name(link.a, link.b) for link in doc.links), "the constellation", "link"
    )
    given = _unique((_link_name(e.a, e.b) for e in entries), "the timeline", "link")
    _check_cover(given, links, "link")


def _check_satellites(
    entries: Iterable[ComputeTimelineDoc], doc: ConstellationDoc
) -> None:
    satellites = {s.id for plane in doc.planes for s in plane.satellites}
    given = _unique((e.satellite for e in entries), "the timeline", "satellite")
    _check_cover(given, satellites, "satellite")


def _link_name(a: str, b: str) -> str:
    """The name of the link between ``a`` and ``b``, the same in either order."""
    return "-".join(sorted((a, b)))


def _unique(names: Iterable[str], where: str, what: str) -> set[str]:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise DocumentError(f"{where} lists {what} {name} twice")
        seen.add(name)
    return seen


def _check_cover(given: set[str], expected: set[str], what: str) -> None:
    unknown = sorted(given - expected)
    if unknown:
        raise DocumentError(
            f"the timeline names a {what} the constellation does not have: "
            + ", ".join(unknown)
        )
    missing = sorted(expected - given)
    if missing:
        raise DocumentError(
            f"the timeline gives no availability for {what}s: " + ", ".join(missing)
        )
