"""The errors a client receives: each error of a lower layer becomes one of the application."""

from __future__ import annotations

from pathlib import Path

import pytest
from sample import sample_instance

import satedge_workflow_scheduler as scheduler
from satedge_workflow_scheduler.application.errors import (
    ApplicationError,
    FileAccessError,
    InfeasibleError,
    InternalError,
    InvalidInputError,
    SolveFailedError,
    SolverUnavailableError,
    application_error,
    translate_errors,
)
from satedge_workflow_scheduler.common.errors import SchedulerError, TimeWindowError
from satedge_workflow_scheduler.domain.errors import InstanceError
from satedge_workflow_scheduler.io.errors import DocumentAccessError, DocumentError
from satedge_workflow_scheduler.scheduling.errors import DeliveryError
from satedge_workflow_scheduler.solvers.errors import (
    BackendError,
    InfeasibleModelError,
    SolverError,
)
from satedge_workflow_scheduler.solvers.milp.errors import (
    MilpConfigError,
    ModelBuildError,
)
from satedge_workflow_scheduler.solvers.sequential.errors import (
    CommittedCalendarError,
    SequentialConfigError,
)


@pytest.mark.parametrize(
    ("raised", "received"),
    [
        (DocumentAccessError("x"), FileAccessError),
        (DocumentError("x"), InvalidInputError),
        (InstanceError("x"), InvalidInputError),
        (CommittedCalendarError("x"), InvalidInputError),
        (TimeWindowError("x"), InvalidInputError),
        (MilpConfigError("x"), InvalidInputError),
        (SequentialConfigError("x"), InvalidInputError),
        (InfeasibleModelError("x"), InfeasibleError),
        (BackendError("x"), SolverUnavailableError),
        (SolverError("x"), SolveFailedError),
        (ModelBuildError("x"), InternalError),
        (DeliveryError("x"), InternalError),
        (SchedulerError("x"), InternalError),
    ],
)
def test_each_error_of_a_lower_layer_has_its_application_error(
    raised: SchedulerError, received: type[ApplicationError]
) -> None:
    assert type(application_error(raised)) is received


def test_the_reasons_of_an_infeasible_instance_reach_the_client() -> None:
    error = application_error(InfeasibleModelError("none", {"r1": "too late"}))
    assert isinstance(error, InfeasibleError)
    assert error.reasons == {"r1": "too late"}


def test_a_translated_error_keeps_the_original_as_its_cause() -> None:
    original = InstanceError("bad")

    @translate_errors
    def use_case() -> None:
        raise original

    with pytest.raises(InvalidInputError) as info:
        use_case()
    assert info.value.__cause__ is original


def test_an_error_that_is_not_of_the_package_passes_unchanged() -> None:
    @translate_errors
    def use_case() -> None:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        use_case()


def test_a_missing_file_is_a_file_access_error(tmp_path: Path) -> None:
    with pytest.raises(FileAccessError, match="absent.yaml"):
        scheduler.load_instance(tmp_path / "absent.yaml")


def test_an_invalid_file_is_an_invalid_input_error(tmp_path: Path) -> None:
    file = tmp_path / "bad.yaml"
    file.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="bad.yaml"):
        scheduler.load_instance(file)


def test_an_unwritable_result_is_a_file_access_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    result = scheduler.solve(
        sample_instance(), scheduler.load_solver_config(_sequential(tmp_path))
    )
    with pytest.raises(FileAccessError):
        scheduler.save_result(result, blocker / "result.json")


def _sequential(folder: Path) -> Path:
    file = folder / "seq.yaml"
    file.write_text('schema_version: "1.0.0"\nmethod: sequential\n', encoding="utf-8")
    return file
