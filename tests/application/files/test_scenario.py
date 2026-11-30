"""A scenario and its files: the instance they describe, and the errors they report."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from sample import sample_instance

from satedge_workflow_scheduler.application import (
    FileAccessError,
    InvalidInputError,
    Result,
    load_instance,
    save_result,
    write_scenario,
)
from satedge_workflow_scheduler.domain.instance import ProblemInstance
from satedge_workflow_scheduler.domain.network import (
    AlwaysAvailable,
    WindowedAvailability,
)
from satedge_workflow_scheduler.domain.requests import Priority
from satedge_workflow_scheduler.rules.deadline import DeadlineMode
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig
from satedge_workflow_scheduler.solvers.sequential.solver import SequentialSolver

SCENARIO = """\
schema_version: "2.0.0"
name: tiny
constellation: constellation.yaml
timeline: timeline.yaml
requests: requests.yaml
epoch: epoch.yaml
"""

CONSTELLATION = """\
schema_version: "2.0.0"
ground_station: G
planes:
  - id: 1
    com: S1
    satellites:
      - {id: S1, plmm_capacity_gb: 10, hpc_rate_gbps: 1, hpc_memory_capacity_gb: 8}
      - {id: S2, plmm_capacity_gb: 10, hpc_rate_gbps: 2, hpc_memory_capacity_gb: 4}
links:
  - {a: S1, b: S2, capacity_gbps: 1, latency_s: 1}
  - {a: G, b: S1, capacity_gbps: 2, latency_s: 1}
"""

S2_PERIODIC = "period_s: 100, phase_s: 50, duration_s: 30, startup_s: 10"

TIMELINE = f"""\
schema_version: "2.0.0"
links:
  - {{a: S2, b: S1, kind: always}}
  - {{a: S1, b: G, kind: windows, windows: [{{start_s: 0, end_s: 1000}}]}}
compute:
  - {{satellite: S1, kind: windows, windows: [{{start_s: 0, end_s: 100}}]}}
  - {{satellite: S2, kind: periodic, {S2_PERIODIC}}}
"""

REQUESTS = """\
schema_version: "2.0.0"
requests:
  - {id: r1, priority: urgent, origin: S2, release_s: 0, deadline_s: 500,
     raw_size_gb: 2, tasks: [{execution_s: 10, output_size_gb: 0.5, memory_gb: 4}]}
"""

EPOCH = """\
schema_version: "2.0.0"
horizon_s: 600
plan_release_s: {S2: null}
"""

FILES = {
    "scenario.yaml": SCENARIO,
    "constellation.yaml": CONSTELLATION,
    "timeline.yaml": TIMELINE,
    "requests.yaml": REQUESTS,
    "epoch.yaml": EPOCH,
}


def _scenario(folder: Path, **changes: str) -> Path:
    """The scenario of the files above in ``folder``, with some files replaced by ``changes``,
    keyed by their name without extension."""
    for name, text in FILES.items():
        (folder / name).write_text(changes.get(Path(name).stem, text), encoding="utf-8")
    return folder / "scenario.yaml"


def test_the_instance_has_the_nodes_links_requests_and_epoch_of_the_files(
    tmp_path: Path,
) -> None:
    instance = load_instance(_scenario(tmp_path))

    assert instance.name == "tiny"
    assert instance.horizon == 600
    assert instance.network.satellite_ids == ("S1", "S2")
    s2 = instance.network.satellite("S2")
    assert (s2.hpc_rate, s2.hpc_memory_capacity) == (2, 4)
    request = instance.request("r1")
    assert (request.priority, request.deadline) == (Priority.URGENT, 500)
    assert request.tasks[0].memory == 4
    assert instance.plan_release == {"S1": 0.0, "S2": math.inf}


def test_the_ends_of_a_link_decide_its_directions(tmp_path: Path) -> None:
    network = load_instance(_scenario(tmp_path)).network

    assert sorted(network.arc_index) == [("S1", "G"), ("S1", "S2"), ("S2", "S1")]
    s1_s2 = network.arcs[network.arc_index[("S1", "S2")]]
    down = network.arcs[network.arc_index[("S1", "G")]]
    assert isinstance(s1_s2.availability, AlwaysAvailable)
    assert isinstance(down.availability, WindowedAvailability)
    assert (down.capacity, down.latency) == (2, 1)


@pytest.mark.parametrize(
    ("ends", "message"),
    [
        ("a: S1, b: X", "X is not a node"),
        ("a: G, b: G", "ground station to itself"),
    ],
)
def test_a_link_joins_known_nodes_and_at_least_one_satellite(
    tmp_path: Path, ends: str, message: str
) -> None:
    constellation = CONSTELLATION.replace("{a: G, b: S1,", f"{{{ends},")
    timeline = TIMELINE.replace("{a: S1, b: G,", f"{{{ends},")
    with pytest.raises(InvalidInputError, match=message):
        load_instance(
            _scenario(tmp_path, constellation=constellation, timeline=timeline)
        )


def test_periodic_windows_repeat_up_to_the_horizon_without_the_startup(
    tmp_path: Path,
) -> None:
    windows = load_instance(_scenario(tmp_path)).network.satellite("S2").hpc_windows

    assert [(w.start, w.end) for w in windows] == [
        (start + 10, start + 30) for start in (50, 150, 250, 350, 450, 550)
    ]


def test_periodic_windows_are_cut_at_zero_and_at_the_horizon(tmp_path: Path) -> None:
    timeline = TIMELINE.replace(
        S2_PERIODIC, "period_s: 100, phase_s: -20, duration_s: 30, startup_s: 0"
    )
    instance = load_instance(_scenario(tmp_path, timeline=timeline))
    windows = instance.network.satellite("S2").hpc_windows.windows

    assert (windows[0].start, windows[0].end) == (0, 10)
    assert (windows[-1].start, windows[-1].end) == (580, 600)


def test_always_available_computing_spans_the_whole_horizon(tmp_path: Path) -> None:
    timeline = TIMELINE.replace(
        "{satellite: S1, kind: windows, windows: [{start_s: 0, end_s: 100}]}",
        "{satellite: S1, kind: always}",
    )
    network = load_instance(_scenario(tmp_path, timeline=timeline)).network
    assert [(w.start, w.end) for w in network.satellite("S1").hpc_windows] == [(0, 600)]


def test_without_a_name_the_scenario_takes_the_name_of_its_file(tmp_path: Path) -> None:
    file = _scenario(tmp_path, scenario=SCENARIO.replace("name: tiny\n", ""))
    assert load_instance(file).name == "scenario"


@pytest.mark.parametrize(
    ("timeline", "message"),
    [
        (TIMELINE.replace("  - {a: S2, b: S1, kind: always}\n", ""), "links: S1-S2"),
        (
            TIMELINE.replace(
                "  - {satellite: S1, kind: windows, windows: [{start_s: 0, end_s: 100}]}\n",
                "",
            ),
            "satellites: S1",
        ),
        (
            TIMELINE.replace("links:\n", "links:\n  - {a: S1, b: S2, kind: always}\n"),
            "lists link S1-S2 twice",
        ),
        (
            TIMELINE.replace("links:\n", "links:\n  - {a: S2, b: G, kind: always}\n"),
            "does not have: G-S2",
        ),
    ],
)
def test_the_timeline_must_cover_the_constellation_exactly(
    tmp_path: Path, timeline: str, message: str
) -> None:
    with pytest.raises(InvalidInputError, match=rf"timeline\.yaml: .*{message}"):
        load_instance(_scenario(tmp_path, timeline=timeline))


@pytest.mark.parametrize(
    "entry",
    [
        "{a: S2, b: S1}",
        "{a: S2, b: S1, kind: sometimes}",
        "{a: S2, b: S1, kind: always, windows: []}",
        "{a: S2, b: S1, kind: periodic}",
    ],
)
def test_an_entry_of_the_timeline_has_a_kind_and_only_its_fields(
    tmp_path: Path, entry: str
) -> None:
    timeline = TIMELINE.replace("{a: S2, b: S1, kind: always}", entry)
    with pytest.raises(InvalidInputError, match=r"timeline\.yaml: links\[0\]"):
        load_instance(_scenario(tmp_path, timeline=timeline))


@pytest.mark.parametrize(
    ("file", "text", "field"),
    [
        (
            "constellation",
            CONSTELLATION.replace(", latency_s: 1}", "}", 1),
            "latency_s",
        ),
        (
            "constellation",
            CONSTELLATION.replace(", hpc_memory_capacity_gb: 8}", "}"),
            "hpc_memory_capacity_gb",
        ),
        ("requests", REQUESTS.replace(", memory_gb: 4}", "}"), "memory_gb"),
        ("requests", REQUESTS.replace(" deadline_s: 500,", ""), "deadline_s"),
    ],
)
def test_a_quantity_of_the_problem_has_no_default(
    tmp_path: Path, file: str, text: str, field: str
) -> None:
    with pytest.raises(InvalidInputError, match=rf"{file}\.yaml: .*{field}"):
        load_instance(_scenario(tmp_path, **{file: text}))


def test_a_file_of_another_major_version_is_rejected(tmp_path: Path) -> None:
    epoch = EPOCH.replace('"2.0.0"', '"1.0.0"')
    with pytest.raises(InvalidInputError, match="unsupported schema version"):
        load_instance(_scenario(tmp_path, epoch=epoch))


def test_a_missing_file_is_a_file_access_error(tmp_path: Path) -> None:
    file = _scenario(tmp_path)
    (tmp_path / "requests.yaml").unlink()
    with pytest.raises(FileAccessError, match=r"requests\.yaml"):
        load_instance(file)


def test_the_committed_calendar_can_be_written_in_the_epoch(tmp_path: Path) -> None:
    epoch = (
        EPOCH
        + """\
committed:
  executions:
    - {request: r1, task: 0, satellite: S2, start_s: 60, end_s: 71.25}
"""
    )
    instance = load_instance(_scenario(tmp_path, epoch=epoch))
    assert instance.committed.request_ids == frozenset({"r1"})


def test_the_committed_calendar_comes_from_a_saved_result_and_its_filter(
    tmp_path: Path,
) -> None:
    offline = load_instance(_scenario(tmp_path))
    run = SequentialSolver(SequentialConfig()).run(offline)
    save_result(
        Result(offline, run, DeadlineMode.HARD, ()), tmp_path / "out" / "r.json"
    )
    epoch = EPOCH + "committed: {result: out/r.json, requests: [r1]}\n"

    instance = load_instance(_scenario(tmp_path, epoch=epoch))
    assert instance.committed == run.solution.schedule.restricted_to(["r1"])


def test_a_committed_block_with_both_result_and_inline_is_rejected(
    tmp_path: Path,
) -> None:
    epoch = (
        EPOCH
        + """\
committed:
  result: out/r.json
  executions:
    - {request: r1, task: 0, satellite: S2, start_s: 60, end_s: 71.25}
"""
    )
    with pytest.raises(InvalidInputError, match="either 'result' or inline"):
        load_instance(_scenario(tmp_path, epoch=epoch))


def _same(a: ProblemInstance, b: ProblemInstance) -> None:
    assert b.name == a.name
    assert b.horizon == a.horizon
    assert b.requests == a.requests
    assert b.network == a.network
    assert dict(b.plan_release) == dict(a.plan_release)
    assert b.committed == a.committed


@pytest.mark.parametrize("name", ["scenario.yaml", "scenario.json"])
def test_a_scenario_written_and_read_back_is_the_same(
    tmp_path: Path, name: str
) -> None:
    original = load_instance(_scenario(tmp_path))
    file = tmp_path / "out" / name
    write_scenario(file, original)

    suffix = Path(name).suffix
    for part in ("constellation", "timeline", "requests", "epoch"):
        assert (file.parent / f"{part}{suffix}").exists()
    _same(original, load_instance(file))


def test_a_scenario_with_a_committed_calendar_is_written_inline(tmp_path: Path) -> None:
    offline = sample_instance()
    run = SequentialSolver(SequentialConfig()).run(offline)
    accepted = run.solution.schedule.restricted_to(run.solution.accepted_ids)
    original = ProblemInstance(
        network=offline.network,
        requests=offline.requests,
        horizon=offline.horizon,
        plan_release=offline.plan_release,
        committed=accepted,
        name="epoch",
    )
    file = tmp_path / "scenario.yaml"
    write_scenario(file, original)

    _same(original, load_instance(file))
