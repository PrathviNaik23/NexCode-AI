from datetime import datetime, timezone

from intelligence.execution_engine.models import (
    ExecutionStatus, TestCaseExecutionResult, TestExecutionResult, TestRunResult,
    TestRunSummary,
)
from intelligence.failure_engine import (
    FailureAnalysisError, FailureAnalysisStatus, FailureType, analyze_failure,
)
from intelligence.test_engine.models import (
    TestAnalysis, TestCaseInfo, TestConfidence, TestFramework, TestTarget, TestType,
)


def _analysis(root):
    case = TestCaseInfo(test_id="tests/test_service.py::test_run@L2", file_path="tests/test_service.py", module_name="tests.test_service", test_name="test_run", test_type=TestType.UNIT, framework=TestFramework.PYTEST, line_number=2,
        targets=[TestTarget(module_name="app.service", file_path="app/service.py", function_name="run", confidence=TestConfidence.HIGH, line_number=3)])
    return TestAnalysis(repository_root=str(root), tests=[case]), case


def _run(case, status=ExecutionStatus.FAILED, traceback=""):
    row = TestCaseExecutionResult(test_id=case.test_id, status=status, traceback=traceback, failure_message=traceback)
    summary = TestRunSummary(total=1, passed=0, failed=1 if status is ExecutionStatus.FAILED else 0,
        errors=1 if status is ExecutionStatus.ERROR else 0, skipped=0, cancelled=0, not_run=0)
    return TestRunResult(execution_id="run", status=ExecutionStatus.FAILED, summary=summary,
        test_results=[row], duration_seconds=0, exit_code=1)


def test_execution_result_to_application_failure_and_test_correlation(tmp_path):
    (tmp_path / "app").mkdir(); (tmp_path / "app/service.py").write_text("def run():\n    raise ValueError('bad')\n")
    (tmp_path / "tests").mkdir(); (tmp_path / "tests/test_service.py").write_text("def test_run():\n    pass\n")
    analysis, case = _analysis(tmp_path)
    trace = f"Traceback (most recent call last):\n  File '{tmp_path}/tests/test_service.py', line 2, in test_run\n    run()\n  File '{tmp_path}/app/service.py', line 2, in run\n    raise ValueError('bad')\nValueError: bad\n"
    result = analyze_failure(_run(case, traceback=trace), test_analysis=analysis)
    assert result.traceback.frames, result.traceback.model_dump()
    assert result.candidates, result.limitations
    assert result.failure_type is FailureType.APPLICATION_FAILURE
    assert result.test_id == case.test_id
    assert result.candidates[0].file_path == "app/service.py"
    assert result.status in {FailureAnalysisStatus.POSSIBLE_ROOT_CAUSE, FailureAnalysisStatus.LIKELY_ROOT_CAUSE}

def test_process_result_correlates_test_from_traceback_and_test_analysis(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_service.py").write_text("def test_run():\n    pass\n")
    analysis, case = _analysis(tmp_path)
    timestamp = datetime.now(timezone.utc)
    result = TestExecutionResult(status=ExecutionStatus.FAILED, duration_seconds=1,
        started_at=timestamp, completed_at=timestamp,
        stderr=f"Traceback (most recent call last):\n  File '{tmp_path}/tests/test_service.py', line 2, in test_run\nAssertionError\n")
    output = analyze_failure(result, repository_root=tmp_path, test_analysis=analysis)
    assert output.test_id == case.test_id
    assert output.failure_type is FailureType.TEST_FAILURE


def test_test_dependency_timeout_collection_and_unknown_classifications(tmp_path):
    analysis, case = _analysis(tmp_path)
    assertion = "Traceback (most recent call last):\n  File 'tests/test_service.py', line 2, in test_run\nAssertionError\n"
    test_result = analyze_failure(_run(case, traceback=assertion), test_analysis=analysis)
    assert test_result.failure_type is FailureType.TEST_FAILURE
    import_error = "Traceback (most recent call last):\n  File 'app/service.py', line 2, in run\nModuleNotFoundError: No module named 'missing_pkg'\n"
    dep_result = analyze_failure(_run(case, traceback=import_error), test_analysis=analysis)
    assert dep_result.failure_type is FailureType.DEPENDENCY_FAILURE
    environment_error = "Traceback (most recent call last):\n  File 'app/service.py', line 2, in run\nImportError: dynamic module load failed\n"
    env_result = analyze_failure(_run(case, traceback=environment_error), test_analysis=analysis)
    assert env_result.failure_type is FailureType.ENVIRONMENT_FAILURE
    timestamp = datetime.now(timezone.utc)
    timeout = TestExecutionResult(status=ExecutionStatus.TIMEOUT, timed_out=True, duration_seconds=1,
        started_at=timestamp, completed_at=timestamp)
    assert analyze_failure(timeout, repository_root=tmp_path).failure_type is FailureType.TIMEOUT_FAILURE
    collection = TestExecutionResult(status=ExecutionStatus.ERROR, duration_seconds=1,
        started_at=timestamp, completed_at=timestamp, stderr="ERROR collecting tests/test_service.py")
    assert analyze_failure(collection, repository_root=tmp_path).failure_type is FailureType.COLLECTION_FAILURE
    unknown = TestExecutionResult(status=ExecutionStatus.FAILED, duration_seconds=1,
        started_at=timestamp, completed_at=timestamp, stdout="output unavailable")
    assert analyze_failure(unknown, repository_root=tmp_path).failure_type is FailureType.UNKNOWN_FAILURE


def test_execution_assertion_classifier_without_application_frame_is_test_failure(tmp_path):
    analysis, case = _analysis(tmp_path)
    result = analyze_failure(_run(case, traceback="AssertionError: expected value"), test_analysis=analysis)
    assert result.failure_type is FailureType.TEST_FAILURE


def test_application_frame_still_wins_when_execution_classifier_sees_assertion(tmp_path):
    analysis, case = _analysis(tmp_path)
    trace = (
        "Traceback (most recent call last):\n"
        "  File 'app/service.py', line 2, in run\n"
        "AssertionError: unexpected result\n"
    )
    result = analyze_failure(_run(case, traceback=trace), test_analysis=analysis)
    assert result.failure_type is FailureType.APPLICATION_FAILURE


def test_outside_traceback_path_is_not_read_or_ranked(tmp_path):
    outside = tmp_path.parent / "outside_failure.py"
    outside.write_text("password = 'hidden-value'\n")
    result = TestExecutionResult(status=ExecutionStatus.FAILED, duration_seconds=1,
        started_at=datetime.now(timezone.utc), completed_at=datetime.now(timezone.utc),
        stderr=f"Traceback (most recent call last):\n  File '{outside}', line 1, in f\nValueError: x\n")
    analysis = analyze_failure(result, repository_root=tmp_path)
    assert analysis.candidates == []
    assert analysis.traceback.frames[0].file_path == str(outside)


def test_missing_repository_is_reported_as_analysis_error():
    result = TestExecutionResult(status=ExecutionStatus.ERROR, duration_seconds=0,
        started_at=datetime.now(timezone.utc), completed_at=datetime.now(timezone.utc))
    try:
        analyze_failure(result)
    except FailureAnalysisError:
        pass
    else:
        raise AssertionError("repository_root must be required")
