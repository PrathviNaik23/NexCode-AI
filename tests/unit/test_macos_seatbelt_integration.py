
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

from intelligence.execution_engine.models import (
    ExecutionStatus,
    TestExecutionRequest,
)
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import (
    ValidationRequest,
    ValidationStatus,
    validate_behavior,
)
from repair_helpers import make_context, make_patch


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="macOS Seatbelt integration test",
)
def test_validation_pipeline_blocks_writes_outside_workspace(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)

    test_file = tmp_path / "tests" / "test_service.py"

    test_file.write_text(
        """
import uuid
from pathlib import Path

from app.service import calculate


def test_calculation_returns_corrected_value():
    assert calculate(1) == 3


def test_outside_workspace_write_is_blocked():
    target = Path("/tmp") / (
        "nexcode-seatbelt-probe-" + uuid.uuid4().hex
    )

    try:
        target.write_text("unauthorized write", encoding="utf-8")
    except PermissionError:
        assert not target.exists()
    else:
        target.unlink(missing_ok=True)
        raise AssertionError(
            "Seatbelt allowed a write outside the disposable workspace"
        )
""",
        encoding="utf-8",
    )

    config = TestExecutionRequest(
        repository_root=str(tmp_path),
        test_paths=["tests/test_service.py"],
        framework=TestFramework.PYTEST,
    )

    request = ValidationRequest(
        repository_root=str(tmp_path),
        patch=make_patch(repair),
        repair_request=repair,
        execute_tests=True,
        execution_authorized=True,
        execution=config,
        include_raw_output=True,
    )

    report = validate_behavior(request)

    print("\n========== BASELINE EXECUTION ==========")
    print("Status:", report.baseline_execution.status)
    print(report.baseline_execution.stdout)

    print("\n========== PATCHED EXECUTION ==========")
    print("Status:", report.patched_execution.status)
    print(report.patched_execution.stdout)

    print("\n========== VALIDATION ==========")
    print("Status:", report.status)
    print("Warnings:", report.warnings)

    assert report.baseline_execution.status is ExecutionStatus.FAILED
    assert report.patched_execution.status is ExecutionStatus.PASSED
    assert report.status is ValidationStatus.VERIFIED
