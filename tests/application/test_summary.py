"""The figures of a solve, as a client reads them."""

from __future__ import annotations

from sample import sample_instance

from satedge_workflow_scheduler.application import solve, summarize
from satedge_workflow_scheduler.solvers.sequential.config import SequentialConfig


def test_the_summary_counts_every_request_once() -> None:
    instance = sample_instance()
    figures = summarize(solve(instance, SequentialConfig()))
    assert figures.requests == len(instance.requests)
    assert figures.accepted + figures.rejected == figures.requests
    assert figures.urgent + figures.non_urgent == figures.requests
    assert figures.urgent_accepted + figures.non_urgent_accepted == figures.accepted


def test_the_summary_describes_the_solve() -> None:
    figures = summarize(solve(sample_instance(), SequentialConfig()))
    assert figures.method == "sequential"
    assert figures.deadline == "hard"
    assert figures.gap is None
    assert figures.violations == ()
