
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
    reason="Docker integration test requires the configured macOS environment",
)
def test_validation_pipeline_isolates_container_writes_from_host_tmp(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)

    # This path is identical inside and outside the container.
    # The container's /tmp must not be the host's /tmp.
    probe_path = f"/tmp/nexcode-docker-isolation-{uuid.uuid4().hex}"
    host_probe = Path(probe_path)

    test_file = tmp_path / "tests" / "test_service.py"
    test_file.write_text(
        f"""
from pathlib import Path

from app.service import calculate


def test_calculation_returns_corrected_value():
    assert calculate(1) == 3


def test_container_tmp_is_writable():
    target = Path({probe_path!r})
    target.write_text("container-only", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "container-only"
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

    assert report.baseline_execution is not None
    assert report.patched_execution is not None

    # The baseline has the original calculation defect.
    assert report.baseline_execution.status is ExecutionStatus.FAILED

    # The repair fixes the calculation, and both container tests pass.
    assert report.patched_execution.status is ExecutionStatus.PASSED

    # A write to container /tmp must not create a file in host /tmp.
    assert not host_probe.exists(), (
        "Container temporary-file write unexpectedly appeared on the host"
    )

    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.comparison_status.value == "aggregate_limited"
    assert any(
        "individual test identifiers" in warning
        for warning in report.warnings
    )
