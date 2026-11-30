"""The io package on its own: documents read from and written to files, and the timeline made
explicit.

No domain object appears here: the translation into the domain is tested with the application.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from satedge_workflow_scheduler.io import (
    JSON,
    YAML,
    DocumentAccessError,
    DocumentError,
    codec_for,
    explicit_timeline,
    read_document,
    write_document,
)
from satedge_workflow_scheduler.io.documents import (
    ConstellationDoc,
    LinkWindowsDoc,
    ResultDoc,
    StatisticsDoc,
    TimelineDoc,
)

CONSTELLATION = """\
schema_version: "2.0.0"
ground_station: G
planes:
  - id: 1
    com: S1
    satellites:
      - {id: S1, plmm_capacity_gb: 10, hpc_rate_gbps: 1, hpc_memory_capacity_gb: 8}
links:
  - {a: S1, b: G, capacity_gbps: 1, latency_s: 1}
"""

TIMELINE = """\
schema_version: "2.0.0"
links:
  - {a: G, b: S1, kind: periodic, period_s: 100, phase_s: 0, duration_s: 20}
compute:
  - {satellite: S1, kind: always}
"""


def _write(tmp_path: Path, text: str, name: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _docs(
    tmp_path: Path, timeline: str = TIMELINE
) -> tuple[TimelineDoc, ConstellationDoc]:
    return (
        read_document(_write(tmp_path, timeline, "timeline.yaml"), TimelineDoc, YAML),
        read_document(
            _write(tmp_path, CONSTELLATION, "constellation.yaml"),
            ConstellationDoc,
            YAML,
        ),
    )


def test_a_yaml_document_written_and_read_back_is_the_same(tmp_path: Path) -> None:
    doc, _ = _docs(tmp_path)
    file = tmp_path / "out" / "again.yaml"
    write_document(file, doc, YAML)

    assert read_document(file, TimelineDoc, YAML) == doc


def test_a_document_reads_the_same_when_written_as_json(tmp_path: Path) -> None:
    doc, _ = _docs(tmp_path)
    file = tmp_path / "timeline.json"
    write_document(file, doc, JSON)

    assert read_document(file, TimelineDoc, JSON) == doc


def test_a_json_document_written_and_read_back_is_the_same(tmp_path: Path) -> None:
    doc = ResultDoc(
        instance="x",
        deadline="hard",
        status="feasible",
        statistics=StatisticsDoc(method="sequential"),
    )
    file = tmp_path / "out" / "result.json"
    write_document(file, doc, JSON)

    assert read_document(file, ResultDoc, JSON) == doc


def test_a_file_that_is_not_json_is_a_document_error(tmp_path: Path) -> None:
    file = _write(tmp_path, "not json", "result.json")
    with pytest.raises(DocumentError, match=r"result\.json: invalid JSON"):
        read_document(file, ResultDoc, JSON)


def test_a_file_that_is_not_yaml_is_a_document_error(tmp_path: Path) -> None:
    file = _write(tmp_path, "links: [unclosed", "timeline.yaml")
    with pytest.raises(DocumentError, match=r"timeline\.yaml: invalid YAML"):
        read_document(file, TimelineDoc, YAML)


def test_the_error_names_the_field_that_is_wrong(tmp_path: Path) -> None:
    file = _write(
        tmp_path, CONSTELLATION.replace("latency_s: 1", "latency_s: x"), "c.yaml"
    )
    with pytest.raises(DocumentError, match=r"c\.yaml: links\[0\]\.latency_s"):
        read_document(file, ConstellationDoc, YAML)


def test_a_missing_file_is_a_document_access_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentAccessError, match="cannot read"):
        read_document(tmp_path / "absent.yaml", TimelineDoc, YAML)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.yaml", YAML), ("a.YML", YAML), ("a.json", JSON), ("a.out", JSON), ("a", JSON)],
)
def test_the_codec_comes_from_the_extension_or_the_default(
    name: str, expected: object
) -> None:
    assert codec_for(Path(name), default=JSON) is expected


def test_the_explicit_timeline_has_the_periodic_windows_up_to_the_horizon(
    tmp_path: Path,
) -> None:
    timeline, constellation = _docs(tmp_path)
    explicit = explicit_timeline(timeline, constellation, horizon=250)

    link = explicit.links[0]
    assert isinstance(link, LinkWindowsDoc)
    assert [(w.start_s, w.end_s) for w in link.windows] == [
        (0, 20),
        (100, 120),
        (200, 220),
    ]
    assert explicit.compute == timeline.compute


@pytest.mark.parametrize(
    "periodic",
    [
        "period_s: 100, phase_s: 0, duration_s: 100",
        "period_s: 100, phase_s: 0, duration_s: 0",
    ],
)
def test_a_periodic_window_is_shorter_than_its_period(
    tmp_path: Path, periodic: str
) -> None:
    text = TIMELINE.replace("period_s: 100, phase_s: 0, duration_s: 20", periodic)
    with pytest.raises(DocumentError, match="shorter than period_s"):
        _docs(tmp_path, text)


def test_a_timeline_without_a_satellite_is_rejected(tmp_path: Path) -> None:
    text = TIMELINE.replace(
        "compute:\n  - {satellite: S1, kind: always}\n", "compute: []\n"
    )
    timeline, constellation = _docs(tmp_path, text)
    with pytest.raises(DocumentError, match="no availability for satellites: S1"):
        explicit_timeline(timeline, constellation, horizon=250)
