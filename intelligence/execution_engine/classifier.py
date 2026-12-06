"""Deterministic broad failure classification without root-cause inference."""
from .models import ExecutionFailureCategory, ExecutionStatus, TestRunResult, is_incomplete_execution


def classify_execution(result: TestRunResult) -> ExecutionFailureCategory | None:
    """Classify a result using timeout, structured outcomes, and common diagnostics."""
    if result.timed_out or result.status is ExecutionStatus.TIMEOUT:
        return ExecutionFailureCategory.TIMEOUT
    if is_incomplete_execution(result):
        return ExecutionFailureCategory.INCOMPLETE_EXECUTION
    text = (result.stdout + "\n" + result.stderr).lower()
    if "error collecting" in text or "collection error" in text:
        return ExecutionFailureCategory.COLLECTION_ERROR
    if "importerror" in text or "modulenotfounderror" in text or "no module named" in text:
        return ExecutionFailureCategory.IMPORT_ERROR
    if result.status is ExecutionStatus.ERROR and result.exit_code not in (None, 0):
        return ExecutionFailureCategory.PROCESS_ERROR
    if result.summary.errors:
        return ExecutionFailureCategory.EXCEPTION_ERROR
    if result.summary.failed:
        return ExecutionFailureCategory.ASSERTION_FAILURE
    if "assertionerror" in text or "assertion failed" in text:
        return ExecutionFailureCategory.ASSERTION_FAILURE
    if "traceback (most recent call last)" in text:
        return ExecutionFailureCategory.EXCEPTION_ERROR
    if result.exit_code not in (None, 0):
        return ExecutionFailureCategory.PROCESS_ERROR
    return None
