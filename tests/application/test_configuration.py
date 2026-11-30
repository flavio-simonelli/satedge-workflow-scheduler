"""The solver configuration built from a solver file and the options of a client."""

from __future__ import annotations

from pathlib import Path

import pytest

from satedge_workflow_scheduler.application import (
    InvalidInputError,
    SolverOptions,
    configure_solver,
)
from satedge_workflow_scheduler.application.usecases.solve import MILP_CONFIG
from satedge_workflow_scheduler.scheduling.deadline import DeadlineMode
from satedge_workflow_scheduler.solvers.milp.config import Level, MilpConfig
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig


@pytest.fixture
def sequential_file(tmp_path: Path) -> Path:
    file = tmp_path / "seq.yaml"
    file.write_text('schema_version: "1.0.0"\nmethod: sequential\n', encoding="utf-8")
    return file


def test_nothing_given_leaves_the_default_to_solve() -> None:
    assert configure_solver() is None


def test_a_milp_option_alone_starts_from_the_milp_base() -> None:
    config = configure_solver(options=SolverOptions(time_limit=5.0))
    assert isinstance(config, MilpConfig)
    assert config.level == MILP_CONFIG.level
    assert config.solve.time_limit == 5.0


def test_a_deadline_alone_starts_from_the_sequential_method() -> None:
    config = configure_solver(options=SolverOptions(deadline="soft"))
    assert isinstance(config, SequentialConfig)
    assert config.deadline == DeadlineMode.SOFT


def test_the_options_override_the_milp() -> None:
    options = SolverOptions(
        method="milp", level=4, deadline="soft", threads=2, verbose=True
    )
    config = configure_solver(options=options)
    assert isinstance(config, MilpConfig)
    assert config.level == Level.ROUTING
    assert config.deadline == DeadlineMode.SOFT
    assert config.solve.threads == 2
    assert config.solve.verbose


def test_the_method_of_the_file_is_kept(sequential_file: Path) -> None:
    config = configure_solver(sequential_file, SolverOptions(deadline="soft"))
    assert isinstance(config, SequentialConfig)
    assert config.deadline == DeadlineMode.SOFT


def test_the_method_of_the_options_wins_over_the_file(sequential_file: Path) -> None:
    config = configure_solver(sequential_file, SolverOptions(method="milp"))
    assert isinstance(config, MilpConfig)


def test_milp_options_with_the_sequential_method_are_invalid() -> None:
    with pytest.raises(InvalidInputError, match="only to the MILP"):
        configure_solver(options=SolverOptions(method="sequential", mip_gap=0.1))


@pytest.mark.parametrize(
    "options",
    [
        SolverOptions(method="simplex"),
        SolverOptions(level=9),
        SolverOptions(deadline="maybe"),
    ],
)
def test_a_value_out_of_its_choices_is_invalid(options: SolverOptions) -> None:
    with pytest.raises(InvalidInputError, match="must be one of"):
        configure_solver(options=options)
