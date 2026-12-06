"""Apply an explicit policy to parsed test outcomes."""
from .models import ExecutionStatus, TestRunResult, ValidationPolicy, ValidationResult, is_incomplete_execution


def validate_test_run(result: TestRunResult, policy: ValidationPolicy | None = None) -> ValidationResult:
    """Return whether test execution meets the selected validation policy."""
    if not isinstance(result, TestRunResult):
        raise TypeError("result must be a TestRunResult")
    policy = policy or ValidationPolicy()
    expected = sorted(row.test_id for row in result.test_results if row.expected and row.status is ExecutionStatus.FAILED)
    xfailed = [row for row in result.test_results if row.expected and row.status is ExecutionStatus.SKIPPED]
    xpassed = [row for row in result.test_results if row.unexpected_pass]
    failed_rows = [row for row in result.test_results if row.status in {ExecutionStatus.FAILED, ExecutionStatus.ERROR}]
    failed = sorted(row.test_id for row in failed_rows)
    unexpected = sorted(row.test_id for row in failed_rows if row.test_id not in expected and not (row.unexpected_pass and policy.allow_xpass))
    if result.timed_out or result.status is ExecutionStatus.TIMEOUT:
        valid, reason = False, "execution timed out"
    elif is_incomplete_execution(result):
        valid, reason = False, "execution output or process cleanup was incomplete"
    elif result.status is ExecutionStatus.ERROR:
        valid, reason = False, "execution or test collection error"
    elif policy.require_at_least_one_test and result.summary.total == 0:
        valid, reason = False, "no tests produced an individual result"
    elif policy.require_all_selected_tests and result.selected_test_count and result.summary.total < result.selected_test_count:
        valid, reason = False, "not all selected tests produced a result"
    elif not policy.allow_skipped and result.summary.skipped > len(xfailed):
        valid, reason = False, "skipped tests are not allowed"
    elif xpassed and not policy.allow_xpass:
        valid, reason = False, "unexpected passes are not allowed"
    elif unexpected:
        valid, reason = False, "one or more tests failed unexpectedly"
    elif xfailed and not policy.allow_xfail:
        valid, reason = False, "xfail tests are not allowed"
    elif expected and not policy.allow_expected_failures:
        valid, reason = False, "expected failures are not allowed"
    elif result.status is ExecutionStatus.FAILED and not (
        failed and len(unexpected) == 0
        and all((test_id in expected and policy.allow_expected_failures)
                or (test_id in {row.test_id for row in xpassed} and policy.allow_xpass)
                for test_id in failed)
    ):
        valid, reason = False, "execution did not pass"
    else:
        valid, reason = True, "execution satisfied validation policy"
    return ValidationResult(valid=valid, status=result.status, reason=reason,
                            failed_tests=failed, unexpected_failures=unexpected,
                            expected_failures=expected, regression_detected=bool(unexpected))
