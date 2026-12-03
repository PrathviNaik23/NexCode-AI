"""Explicit adapter from static TestAnalysis to an execution request."""
from intelligence.test_engine.models import TestAnalysis
from .command import ExecutionError
from .models import TestExecutionRequest


def create_execution_request(analysis: TestAnalysis, *, test_ids: list[str] | None = None,
                             timeout_seconds: float = 300.0) -> TestExecutionRequest:
    """Create, but never run, a request for relevant tests from TestAnalysis."""
    if not isinstance(analysis, TestAnalysis):
        raise ExecutionError("analysis must be a TestAnalysis")
    selected = set(test_ids) if test_ids is not None else {item.test_id for item in analysis.relevant_tests}
    known = {item.test_id: item for item in analysis.tests}
    if not selected:
        raise ExecutionError("analysis has no selected relevant tests")
    if selected - known.keys():
        raise ExecutionError("selection contains test IDs absent from TestAnalysis")
    frameworks = {known[test_id].framework for test_id in selected}
    if len(frameworks) != 1 or next(iter(frameworks)).value not in {"pytest", "unittest"}:
        raise ExecutionError("selected tests must use one supported framework")
    return TestExecutionRequest(
        repository_root=analysis.repository_root,
        test_paths=sorted({known[test_id].file_path for test_id in selected}),
        test_ids=sorted(selected), framework=next(iter(frameworks)), timeout_seconds=timeout_seconds,
    )
