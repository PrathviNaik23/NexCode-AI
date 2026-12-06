"""Deterministic comparison of complete baseline and patched test outcomes."""
from collections import Counter

from intelligence.execution_engine.models import ExecutionStatus, TestRunResult
from .models import ComparisonStatus, RegressionComparison

_FAIL = {ExecutionStatus.FAILED, ExecutionStatus.ERROR}
_PASS = {ExecutionStatus.PASSED}


def compare_runs(baseline: TestRunResult, patched: TestRunResult) -> RegressionComparison:
    for label, run in (("baseline", baseline), ("patched", patched)):
        reason = _incomplete_reason(run)
        if reason:
            return RegressionComparison(status=ComparisonStatus.INCOMPLETE,
                                        warnings=[f"{label} execution is incomplete: {reason}"])
    left = {row.test_id: row.status for row in baseline.test_results}
    right = {row.test_id: row.status for row in patched.test_results}
    if left and right and set(left) == set(right):
        resolved = sorted(k for k in left if left[k] in _FAIL and right[k] in _PASS)
        new = sorted(k for k in left if left[k] is ExecutionStatus.PASSED and right[k] in _FAIL)
        unchanged = sorted(k for k in left if left[k] in _FAIL and right[k] in _FAIL)
        # Any baseline state that was not already failing becomes a regression
        # when it fails. A skipped baseline test becoming failed must not be
        # hidden by a different test's resolved failure.
        regressions = sorted(
            k for k in left
            if (left[k] not in _FAIL and right[k] in _FAIL)
            or (left[k] is ExecutionStatus.PASSED and right[k] is not ExecutionStatus.PASSED)
            or (left[k] in _FAIL and right[k] not in _FAIL and right[k] is not ExecutionStatus.PASSED)
        )
        return RegressionComparison(status=ComparisonStatus.INDIVIDUAL,
                                    resolved_failures=resolved, new_failures=new,
                                    unchanged_failures=unchanged, regressions=regressions)
    warnings = ["individual test identifiers were unavailable or differed; aggregate comparison is limited"]
    bfail = baseline.summary.failed + baseline.summary.errors
    pfail = patched.summary.failed + patched.summary.errors
    resolved = ["aggregate failures reduced"] if bfail > pfail else []
    regressions = ["aggregate failures increased"] if pfail > bfail else []
    unchanged = ["aggregate failures remain"] if bfail == pfail and bfail else []
    if bfail > pfail and pfail:
        unchanged = ["aggregate failures remain"]
    return RegressionComparison(status=ComparisonStatus.AGGREGATE_LIMITED,
                                resolved_failures=resolved, regressions=regressions,
                                unchanged_failures=unchanged, warnings=warnings)


def _incomplete_reason(run: TestRunResult) -> str | None:
    if not isinstance(run.status, ExecutionStatus):
        return "execution status is unsupported"
    if any(not isinstance(row.status, ExecutionStatus) for row in run.test_results):
        return "one or more test results have an unsupported status"
    if run.timed_out or run.status in {ExecutionStatus.TIMEOUT, ExecutionStatus.ERROR,
                                       ExecutionStatus.CANCELLED, ExecutionStatus.NOT_RUN,
                                       ExecutionStatus.INCOMPLETE}:
        return "execution did not complete successfully"
    if not run.output_capture_complete or run.stdout_truncated or run.stderr_truncated:
        return "output capture was incomplete"
    if not run.process_group_cleanup_complete or run.execution_warnings:
        return "descendant process cleanup was not confirmed"
    if run.summary.total == 0 or run.summary.not_run > 0:
        return "test results are missing or not run"
    if run.summary.cancelled > 0:
        return "one or more selected tests were cancelled"
    if run.selected_test_count and run.summary.total != run.selected_test_count:
        return "selected test count does not match returned result count"
    if run.test_results:
        identifiers = [row.test_id for row in run.test_results]
        if any(not item.strip() for item in identifiers) or len(identifiers) != len(set(identifiers)):
            return "individual test identifiers are missing or duplicated"
        if len(run.test_results) != run.summary.total:
            return "individual result count does not match the summary total"
        counts = Counter(_summary_key(row.status) for row in run.test_results)
        expected = {"passed": run.summary.passed, "failed": run.summary.failed,
                    "errors": run.summary.errors, "skipped": run.summary.skipped,
                    "cancelled": run.summary.cancelled, "not_run": run.summary.not_run}
        if any(counts.get(key, 0) != value for key, value in expected.items()):
            return "individual results conflict with aggregate counts"
    elif run.selected_test_count:
        return "selected tests did not produce individual results"
    if run.status is ExecutionStatus.PASSED and (run.summary.failed or run.summary.errors):
        return "passed execution reports failures"
    if run.status is ExecutionStatus.FAILED and not (run.summary.failed or run.summary.errors):
        return "failed execution has no classified failing tests"
    if run.status is ExecutionStatus.SKIPPED and (
            not run.summary.skipped or run.summary.passed or run.summary.failed or run.summary.errors):
        return "skipped execution conflicts with its result counts"
    if (run.summary.skipped and not run.summary.passed and not run.summary.failed and
            not run.summary.errors and run.status is ExecutionStatus.PASSED):
        return "execution status conflicts with all-skipped results"
    if run.status is ExecutionStatus.ERROR:
        return "execution engine reported an error"
    return None


def _summary_key(status: ExecutionStatus) -> str:
    if status is ExecutionStatus.ERROR:
        return "errors"
    return status.value
