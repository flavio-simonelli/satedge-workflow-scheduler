"""The io package on its own: documents read from and written to files, and made explicit.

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
    explicit_document,
    explicit_topology,
    read_document,
    write_document,
)
from satedge_workflow_scheduler.io.documents import (
    ExplicitTopologyDoc,
    InstanceDoc,
    ResultDoc,
    StatisticsDoc,
)

EXPLICIT = """\
schema_version: "1.0.0"
ground_station: G
topology:
  kind: explicit
  planes:
    - id: 1
      com: S1
      satellites:
        - {id: S1, plmm_capacity_gb: 10, hpc_windows: [{start_s: 0, end_s: 100}]}
  links:
    - {a: S1, b: G, capacity_gbps: 1, latency_s: 1}
requests:
  - {id: r1, priority: urgent, origin: S1, release_s: 10, raw_size_gb: 1,
     tasks: [{execution_s: 5, output_size_gb: 0.5}]}
  - {id: r2, priority: non_urgent, origin: S1, release_s: 0, deadline_s: 50,
     raw_size_gb: 1, tasks: [{execution_s: 5, output_size_gb: 0.5}]}
"""

RING = """\
schema_version: "1.0.0"
horizon_s: 300
topology:
  kind: ring_constellation
  planes: 2
  satellites_per_plane: 3
  com_index: 0
  plmm_capacity_gb: 10
  hpc: {period_s: 100, duration_s: 30, startup_s: 10}
  intra_link: {capacity_gbps: 1, latency_s: 0.01}
"""


def _write(tmp_path: Path, text: str, name: str = "instance.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_yaml_document_written_and_read_back_is_the_same(tmp_path: Path) -> None:
    doc = read_document(_write(tmp_path, EXPLICIT), InstanceDoc, YAML)
    file = tmp_path / "out" / "again.yaml"
    write_document(file, doc, YAML)

    assert read_document(file, InstanceDoc, YAML) == doc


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


def test_a_missing_file_is_a_document_access_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentAccessError, match="cannot read"):
        read_document(tmp_path / "absent.yaml", InstanceDoc, YAML)


def test_the_explicit_document_has_every_deadline_and_the_horizon(
    tmp_path: Path,
) -> None:
    doc = explicit_document(
        read_document(_write(tmp_path, EXPLICIT), InstanceDoc, YAML)
    )

    deadlines = {r.id: r.deadline_s for r in doc.requests}
    assert deadlines == {"r1": 10 + 7200.0, "r2": 50.0}
    assert doc.horizon_s == 10 + 7200.0


def test_a_ring_is_expanded_into_explicit_planes_and_links(tmp_path: Path) -> None:
    doc = explicit_document(read_document(_write(tmp_path, RING), InstanceDoc, YAML))

    topology = explicit_topology(doc)
    assert isinstance(topology, ExplicitTopologyDoc)
    assert [p.com for p in topology.planes] == ["COM1", "COM2"]
    assert all(len(p.satellites) == 3 for p in topology.planes)


def test_a_ring_is_not_explicit_until_it_is_expanded(tmp_path: Path) -> None:
    doc = read_document(_write(tmp_path, RING), InstanceDoc, YAML)
    with pytest.raises(DocumentError, match="not explicit"):
        explicit_topology(doc)


def test_without_requests_the_horizon_is_required(tmp_path: Path) -> None:
    text = RING.replace("horizon_s: 300\n", "")
    doc = read_document(_write(tmp_path, text), InstanceDoc, YAML)
    with pytest.raises(DocumentError, match="horizon_s is required"):
        explicit_document(doc)


def test_a_file_that_is_not_yaml_is_a_document_error(tmp_path: Path) -> None:
    file = _write(tmp_path, "requests: [unclosed")
    with pytest.raises(DocumentError, match=r"instance\.yaml: invalid YAML"):
        read_document(file, InstanceDoc, YAML)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.yaml", YAML), ("a.YML", YAML), ("a.json", JSON), ("a.out", JSON), ("a", JSON)],
)
def test_the_codec_comes_from_the_extension_or_the_default(
    name: str, expected: object
) -> None:
    assert codec_for(Path(name), default=JSON) is expected


def test_a_yaml_document_reads_the_same_when_written_as_json(tmp_path: Path) -> None:
    doc = read_document(_write(tmp_path, EXPLICIT), InstanceDoc, YAML)
    file = tmp_path / "instance.json"
    write_document(file, doc, JSON)

    assert read_document(file, InstanceDoc, JSON) == doc
