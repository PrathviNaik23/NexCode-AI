import pytest
from pydantic import ValidationError
from intelligence.execution_engine import ExecutionStatus, TestExecutionRequest, TestRunSummary
from intelligence.test_engine.models import TestFramework

def test_strict_models_and_summary_counts():
    assert TestRunSummary(total=1, passed=1, failed=0, errors=0, skipped=0, cancelled=0, not_run=0).total == 1
    with pytest.raises(ValidationError):
        TestRunSummary(total=2, passed=1, failed=0, errors=0, skipped=0, cancelled=0, not_run=0)
    with pytest.raises(ValidationError):
        TestExecutionRequest(repository_root=".", test_paths=["x.py"], framework=TestFramework.PYTEST, extra="x")
    assert ExecutionStatus.PASSED.value == "passed"
