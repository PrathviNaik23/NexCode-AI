"""Deterministic, explicitly invoked test execution and validation foundation.

Subprocess execution is not sandboxing; selected repository tests run with the
current user's operating-system privileges.
"""
from .classifier import classify_execution
from .command import ExecutionError, ProcessLaunchError, build_execution_command
from .integration import create_execution_request
from .models import (
    ExecutionFailureCategory, ExecutionStatus, ParsedTestOutput,
    TestCaseExecutionResult, TestExecutionRequest, TestExecutionResult,
    TestRunResult, TestRunSummary, ValidationPolicy, ValidationResult,
)
from .parser import parse_test_output
from .runner import run_tests
from .validator import validate_test_run

__all__ = [
    "ExecutionError", "ExecutionFailureCategory", "ExecutionStatus", "ParsedTestOutput", "ProcessLaunchError",
    "TestCaseExecutionResult", "TestExecutionRequest", "TestExecutionResult",
    "TestRunResult", "TestRunSummary", "ValidationPolicy", "ValidationResult",
    "build_execution_command", "classify_execution", "create_execution_request",
    "parse_test_output", "run_tests", "validate_test_run",
]
