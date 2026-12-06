from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from intelligence.execution_engine.models import (
    ExecutionStatus, TestExecutionRequest, TestRunResult, TestRunSummary, TestCaseExecutionResult,
)
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import (
    ComparisonStatus, PatchApplicationStatus, ValidationRequest, ValidationStatus,
    WorkspaceLimits, WorkspaceStatus, compare_runs, validate_behavior,
)
from intelligence.validation_engine.workspace import WorkspaceError, copy_repository
from repair_helpers import ORIGINAL, make_context, make_patch


def run(rows, *, status=None, failed=None, total=None):
    cases = [TestCaseExecutionResult(test_id=name, status=state) for name, state in rows]
    failed_count = sum(row.status is ExecutionStatus.FAILED for row in cases) if failed is None else failed
    total_count = len(cases) if total is None else total
    status = status or (ExecutionStatus.FAILED if failed_count else ExecutionStatus.PASSED)
    return TestRunResult(
        execution_id="run", status=status,
        summary=TestRunSummary(total=total_count, passed=max(0, total_count - failed_count), failed=failed_count,
                               errors=0, skipped=0, cancelled=0, not_run=0),
        test_results=cases, duration_seconds=0, selected_test_count=len(cases),
    )


def test_comparison_resolved_regressed_unchanged_and_incomplete():
    baseline = run([("a", ExecutionStatus.FAILED), ("b", ExecutionStatus.FAILED)])
    patched = run([("a", ExecutionStatus.PASSED), ("b", ExecutionStatus.FAILED)])
    result = compare_runs(baseline, patched)
    assert result.resolved_failures == ["a"]
    assert result.unchanged_failures == ["b"]
    assert result.status is ComparisonStatus.INDIVIDUAL

    regressed = compare_runs(run([("a", ExecutionStatus.PASSED)]), run([("a", ExecutionStatus.FAILED)]))
    assert regressed.regressions == ["a"]
    assert compare_runs(baseline, run([], status=ExecutionStatus.TIMEOUT)).status is ComparisonStatus.INCOMPLETE
    assert compare_runs(run([("a", ExecutionStatus.PASSED)], status=ExecutionStatus.PASSED),
                        run([("a", ExecutionStatus.PASSED)], status=ExecutionStatus.PASSED)).status is ComparisonStatus.INDIVIDUAL


def test_aggregate_comparison_is_marked_limited():
    result = compare_runs(run([], failed=2, total=4), run([], failed=1, total=4))
    assert result.status is ComparisonStatus.AGGREGATE_LIMITED
    assert result.resolved_failures


def test_authorization_is_required_before_workspace(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=False)
    result = validate_behavior(request)
    assert result.status is ValidationStatus.BLOCKED
    assert result.workspace_status is WorkspaceStatus.NOT_CREATED


def test_patch_only_changes_temporary_copy(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    source = tmp_path / "app/service.py"
    original = source.read_bytes()
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    result = validate_behavior(request)
    assert result.status is ValidationStatus.INCONCLUSIVE
    assert result.patch_status is PatchApplicationStatus.APPLIED
    assert result.workspace_status is WorkspaceStatus.CLEANED
    assert source.read_bytes() == original == ORIGINAL.encode()
    assert str(tmp_path) not in result.model_dump_json()


def test_invalid_patch_is_rejected_before_workspace(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path),
                                patch=make_patch(repair, expected_text="wrong\n"), repair_request=repair)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.patch_status is PatchApplicationStatus.REJECTED
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_execution_config_is_equivalent_and_verified_requires_comparison(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    calls = []
    results = iter([
        run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)]),
        run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)], status=ExecutionStatus.PASSED),
    ])
    def fake_run(cfg):
        calls.append(cfg)
        value = next(results)
        return value.model_copy(update={"stdout": f"output from {cfg.repository_root}",
                                        "test_results": [row.model_copy(update={"traceback": cfg.repository_root})
                                                         for row in value.test_results]})
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(request)
    assert len(calls) == 2
    assert calls[0].test_paths == calls[1].test_paths == config.test_paths
    assert calls[0].test_ids == calls[1].test_ids == config.test_ids
    assert calls[0].repository_root != calls[1].repository_root
    assert report.status is ValidationStatus.VERIFIED
    report_test_id = report.resolved_failures[0]
    assert report_test_id.startswith("test-")
    assert report.baseline_execution.test_results[0].test_id == report_test_id
    assert report.patched_execution.test_results[0].test_id == report_test_id
    assert "tests/test_service.py::test_calculate" not in report.model_dump_json()
    assert report.baseline_execution.working_directory == ""
    assert any("not an execution sandbox" in item for item in report.limitations)
    serialized = report.model_dump_json()
    assert all(os.path.realpath(call.repository_root) not in serialized for call in calls)


def test_absolute_and_traversal_request_paths_rejected(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    for path in ("../outside", str(tmp_path / "tests/test_service.py")):
        config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=[path], framework=TestFramework.PYTEST)
        request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                    execute_tests=True, execution_authorized=True, execution=config)
        report = validate_behavior(request)
        assert report.status is ValidationStatus.BLOCKED
        assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_symlink_rejected_and_cleanup_is_managed(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    outside = tmp_path / "outside"; outside.write_text("secret")
    (source / "link").symlink_to(outside)
    destination = tmp_path / "copy"; destination.mkdir()
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits())
    assert outside.read_text() == "secret"


def test_oversized_repository_rejected(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    (source / "large").write_bytes(b"12345")
    destination = tmp_path / "copy"; destination.mkdir()
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits(max_file_bytes=4))


def test_missing_execution_config_rejected_before_workspace(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_execution_error_is_incomplete_and_workspaces_are_cleaned(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    created, removed = [], []
    real_create = orchestrator.create_directory_at
    real_remove = orchestrator.remove_tree_at

    def track_create(parent_fd, prefix):
        name, descriptor = real_create(parent_fd, prefix)
        created.append(name)
        return name, descriptor

    def track_remove(parent_fd, name):
        removed.append(name)
        return real_remove(parent_fd, name)

    monkeypatch.setattr(orchestrator, "create_directory_at", track_create)
    monkeypatch.setattr(orchestrator, "remove_tree_at", track_remove)
    monkeypatch.setattr(orchestrator, "run_tests", lambda _: (_ for _ in ()).throw(OSError("launch failed")))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.baseline_execution.status is ExecutionStatus.ERROR
    assert report.patched_execution.status is ExecutionStatus.ERROR
    assert report.workspace_status is WorkspaceStatus.CLEANED
    runtimes = [name for name in created if name.startswith(".nexcode-runtime-")]
    assert runtimes and all(name in removed for name in runtimes)
    assert not os.path.exists(os.path.join(os.path.dirname(created[0]), created[0]))
