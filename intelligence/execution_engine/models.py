"""Strict models for explicitly requested local test execution."""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from intelligence.test_engine.models import TestFramework


class ExecutionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class ExecutionStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    NOT_RUN = "not_run"
    INCOMPLETE = "incomplete"


class TestExecutionRequest(ExecutionModel):
    repository_root: str = Field(min_length=1)
    test_paths: list[str] = Field(min_length=1)
    test_ids: list[str] = Field(default_factory=list)
    framework: TestFramework
    timeout_seconds: float = Field(default=300.0, gt=0, le=3600)
    environment: dict[str, str] = Field(default_factory=dict)
    working_directory: str | None = None
    max_stdout_bytes: int = Field(default=1_000_000, ge=0, le=20_000_000)
    max_stderr_bytes: int = Field(default=1_000_000, ge=0, le=20_000_000)
    # Internal launch binding supplied by the validation engine after it verified
    # a workspace copy: the descriptor of that directory object and the identity
    # the launcher must still observe. Excluded from serialization and never
    # accepted from a client, so a request cannot name its own execution root.
    launch_directory_fd: int | None = Field(default=None, exclude=True, ge=0)
    launch_directory_identity: tuple[int, int] | None = Field(default=None, exclude=True)

    @field_validator("test_paths")
    @classmethod
    def ordered_paths(cls, value: list[str]) -> list[str]:
        if len(value) > 500:
            raise ValueError("at most 500 test paths are allowed")
        if any(not p or "\x00" in p for p in value):
            raise ValueError("test paths must be non-empty and contain no NUL")
        if value != sorted(set(value)):
            raise ValueError("test_paths must be unique and sorted")
        return value

    @field_validator("test_ids")
    @classmethod
    def ordered_ids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(not item for item in value):
            raise ValueError("test_ids must be non-empty, unique, and sorted")
        return value

    @field_validator("environment")
    @classmethod
    def controlled_environment(cls, value: dict[str, str]) -> dict[str, str]:
        allowed = {"PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE"}
        if set(value) - allowed:
            raise ValueError("environment contains unsupported variables")
        for key, val in value.items():
            if not key or "\x00" in key or "\x00" in val:
                raise ValueError("environment keys and values cannot contain NUL")
        return value

    @model_validator(mode="after")
    def validate_root(self) -> TestExecutionRequest:
        if not self.repository_root.strip():
            raise ValueError("repository_root cannot be blank")
        return self


class TestCaseExecutionResult(ExecutionModel):
    test_id: str = Field(min_length=1)
    status: ExecutionStatus
    duration_seconds: float | None = Field(default=None, ge=0)
    failure_message: str | None = None
    traceback: str | None = None
    stdout: str = ""
    stderr: str = ""
    expected: bool = False
    unexpected_pass: bool = False


class TestExecutionResult(ExecutionModel):
    """One process invocation's raw execution details."""
    status: ExecutionStatus
    exit_code: int | None = None
    duration_seconds: float = Field(ge=0)
    stdout: str = ""
    stderr: str = ""
    command: list[str] = Field(default_factory=list)
    working_directory: str = ""
    timed_out: bool = False
    signal: int | None = None
    started_at: datetime
    completed_at: datetime
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class TestRunSummary(ExecutionModel):
    total: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    errors: int = Field(ge=0)
    skipped: int = Field(ge=0)
    cancelled: int = Field(ge=0)
    not_run: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_match(self) -> TestRunSummary:
        if self.total != sum((self.passed, self.failed, self.errors, self.skipped, self.cancelled, self.not_run)):
            raise ValueError("total must equal the sum of result counts")
        return self


class TestRunResult(ExecutionModel):
    execution_id: str = Field(min_length=1)
    status: ExecutionStatus
    summary: TestRunSummary
    test_results: list[TestCaseExecutionResult] = Field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_seconds: float = Field(ge=0)
    exit_code: int | None = None
    command: list[str] = Field(default_factory=list)
    working_directory: str = ""
    timed_out: bool = False
    signal: int | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    selected_test_count: int = Field(default=0, ge=0)
    output_capture_complete: bool = True
    process_group_cleanup_complete: bool = Field(
        default=True,
        description="Whether the managed process group is gone; detached processes cannot be observed here.",
    )
    execution_warnings: list[str] = Field(default_factory=list)


class ValidationPolicy(ExecutionModel):
    require_all_selected_tests: bool = True
    allow_skipped: bool = False
    allow_expected_failures: bool = False
    allow_xfail: bool = False
    allow_xpass: bool = False
    require_at_least_one_test: bool = True


class ValidationResult(ExecutionModel):
    valid: bool
    status: ExecutionStatus
    reason: str = Field(min_length=1)
    failed_tests: list[str] = Field(default_factory=list)
    unexpected_failures: list[str] = Field(default_factory=list)
    expected_failures: list[str] = Field(default_factory=list)
    regression_detected: bool


class ExecutionFailureCategory(StrEnum):
    ASSERTION_FAILURE = "assertion_failure"
    EXCEPTION_ERROR = "exception_error"
    COLLECTION_ERROR = "collection_error"
    IMPORT_ERROR = "import_error"
    TIMEOUT = "timeout"
    INCOMPLETE_EXECUTION = "incomplete_execution"
    PROCESS_ERROR = "process_error"
    ENVIRONMENT_ERROR = "environment_error"
    UNKNOWN_FAILURE = "unknown_failure"


class ParsedTestOutput(ExecutionModel):
    framework: TestFramework
    test_results: list[TestCaseExecutionResult] = Field(default_factory=list)
    collection_error: bool = False
    reliable: bool = False
    summary: TestRunSummary = Field(default_factory=lambda: TestRunSummary(total=0, passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0))


def is_incomplete_execution(result: TestRunResult) -> bool:
    """Return whether execution status, output capture, truncation, or cleanup is incomplete."""
    return (
        result.status in {ExecutionStatus.INCOMPLETE, ExecutionStatus.CANCELLED, ExecutionStatus.NOT_RUN}
        or not result.output_capture_complete
        or result.stdout_truncated
        or result.stderr_truncated
        or not result.process_group_cleanup_complete
        or bool(result.execution_warnings)
    )
