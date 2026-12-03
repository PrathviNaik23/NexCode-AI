from intelligence.execution_engine import ExecutionFailureCategory, ExecutionStatus, TestRunResult, TestRunSummary, classify_execution

def result(**kwargs):
    base = dict(execution_id="x", status=ExecutionStatus.FAILED, summary=TestRunSummary(total=0, passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0), duration_seconds=0.1, exit_code=1)
    base.update(kwargs)
    return TestRunResult(**base)

def test_classification():
    assert classify_execution(result(stdout="AssertionError")) is ExecutionFailureCategory.ASSERTION_FAILURE
    assert classify_execution(result(stdout="ImportError: no module named x")) is ExecutionFailureCategory.IMPORT_ERROR
    assert classify_execution(result(stdout="ERROR collecting foo.py")) is ExecutionFailureCategory.COLLECTION_ERROR
    assert classify_execution(result(status=ExecutionStatus.TIMEOUT, timed_out=True)) is ExecutionFailureCategory.TIMEOUT
