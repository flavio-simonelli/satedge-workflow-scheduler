"""The examples: every scenario of ``examples/`` loads, and the heuristic finds a valid plan."""

from __future__ import annotations

from pathlib import Path

import pytest

from satedge_workflow_scheduler.application import load_instance, solve

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCENARIOS = sorted(EXAMPLES.glob("**/scenario*.yaml"))


def test_there_are_examples() -> None:
    assert SCENARIOS


@pytest.mark.parametrize(
    "scenario", SCENARIOS, ids=lambda p: str(p.relative_to(EXAMPLES))
)
def test_the_example_loads_and_has_a_valid_plan(scenario: Path) -> None:
    result = solve(load_instance(scenario))
    assert result.violations == ()
