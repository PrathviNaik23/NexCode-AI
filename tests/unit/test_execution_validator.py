from intelligence.execution_engine import ExecutionStatus, TestCaseExecutionResult, TestRunResult, TestRunSummary, ValidationPolicy, validate_test_run

def make(status=ExecutionStatus.PASSED, rows=None):
    rows = rows or []
    counts = dict(total=len(rows), passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0)
    for row in rows:
        key = "errors" if row.status is ExecutionStatus.ERROR else row.status.value
        counts[key] += 1
    return TestRunResult(execution_id="x", status=status, summary=TestRunSummary(**counts), test_results=rows, duration_seconds=0, exit_code=0)

def test_pass_fail_skip_empty_and_policy():
    passed = TestCaseExecutionResult(test_id="a", status=ExecutionStatus.PASSED)
    failed = TestCaseExecutionResult(test_id="b", status=ExecutionStatus.FAILED)
    skipped = TestCaseExecutionResult(test_id="c", status=ExecutionStatus.SKIPPED)
    assert validate_test_run(make(rows=[passed])).valid
    assert not validate_test_run(make(ExecutionStatus.FAILED, [failed])).valid
    assert not validate_test_run(make(rows=[skipped])).valid
    assert validate_test_run(make(rows=[skipped]), ValidationPolicy(allow_skipped=True)).valid
    assert not validate_test_run(make()).valid
    assert not validate_test_run(make(ExecutionStatus.TIMEOUT)).valid

def test_expected_failure_and_xfail_xpass_policies():
    expected = TestCaseExecutionResult(test_id="expected", status=ExecutionStatus.FAILED, expected=True)
    xfail = TestCaseExecutionResult(test_id="xfail", status=ExecutionStatus.SKIPPED, expected=True)
    xpass = TestCaseExecutionResult(test_id="xpass", status=ExecutionStatus.FAILED, unexpected_pass=True)
    assert validate_test_run(make(ExecutionStatus.FAILED, [expected]), ValidationPolicy(allow_expected_failures=True)).valid
    assert validate_test_run(make(rows=[xfail]), ValidationPolicy(allow_xfail=True)).valid
    assert not validate_test_run(make(ExecutionStatus.FAILED, [xpass])).valid
    assert validate_test_run(make(ExecutionStatus.FAILED, [xpass]), ValidationPolicy(allow_xpass=True)).valid


def test_incomplete_truncated_and_warning_runs_are_never_valid():
    passed = TestCaseExecutionResult(test_id="a", status=ExecutionStatus.PASSED)
    for status in (ExecutionStatus.INCOMPLETE, ExecutionStatus.CANCELLED, ExecutionStatus.NOT_RUN):
        verdict = validate_test_run(make(status=status, rows=[passed]))
        assert not verdict.valid
    for update in (
        {"output_capture_complete": False},
        {"process_group_cleanup_complete": False},
        {"stdout_truncated": True},
        {"stderr_truncated": True},
        {"execution_warnings": ["incomplete capture"]},
    ):
        run = make(status=ExecutionStatus.PASSED, rows=[passed]).model_copy(update=update)
        verdict = validate_test_run(run)
        assert not verdict.valid
        assert "incomplete" in verdict.reason
