"""Strict models for isolated behavioral validation."""
from __future__ import annotations

from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intelligence.execution_engine.models import TestExecutionRequest, TestRunResult
from intelligence.repair_engine.models import GeneratedPatch, RepairRequest


class ValidationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class ValidationStatus(StrEnum):
    VERIFIED = "verified"
    REGRESSION_DETECTED = "regression_detected"
    IMPROVED_WITH_REMAINING_FAILURES = "improved_with_remaining_failures"
    UNCHANGED = "unchanged"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"
    FAILED = "failed"


class WorkspaceStatus(StrEnum):
    NOT_CREATED = "not_created"
    CREATED = "created"
    CLEANED = "cleaned"
    CLEANUP_FAILED = "cleanup_failed"


class PatchApplicationStatus(StrEnum):
    NOT_ATTEMPTED = "not_attempted"
    APPLIED = "applied"
    REJECTED = "rejected"
    FAILED = "failed"


class ComparisonStatus(StrEnum):
    INDIVIDUAL = "individual"
    AGGREGATE_LIMITED = "aggregate_limited"
    INCOMPLETE = "incomplete"
    NOT_COMPARABLE = "not_comparable"


class WorkspaceLimits(ValidationModel):
    max_file_bytes: int = Field(default=5_000_000, ge=1, le=100_000_000)
    max_total_bytes: int = Field(default=100_000_000, ge=1, le=2_000_000_000)
    max_files: int = Field(default=20_000, ge=1, le=500_000)
    max_entries: int = Field(default=100_000, ge=1, le=1_000_000)
    max_depth: int = Field(default=128, ge=1, le=1024)


class ValidationRequest(ValidationModel):
    repository_root: str = Field(min_length=1)
    patch: GeneratedPatch
    repair_request: RepairRequest
    execute_tests: bool = False
    execution_authorized: bool = False
    execution: TestExecutionRequest | None = None
    temporary_base_directory: str | None = None
    excluded_directories: list[str] = Field(
        default_factory=list,
        description="Explicitly excluded source directories; never populated by default.",
    )
    include_raw_output: bool = Field(default=False, description="Opt in to best-effort redacted process output in reports.")
    limits: WorkspaceLimits = Field(default_factory=WorkspaceLimits)

    @field_validator("excluded_directories")
    @classmethod
    def ordered_exclusions(cls, value: list[str]) -> list[str]:
        if len(value) > 50:
            raise ValueError("at most 50 excluded directories are allowed")
        if any(not item or "\x00" in item for item in value):
            raise ValueError("excluded directories must be non-empty and contain no NUL")
        if value != sorted(set(value)):
            raise ValueError("excluded directories must be unique and sorted")
        return value


class RegressionComparison(ValidationModel):
    status: ComparisonStatus
    resolved_failures: list[str] = Field(default_factory=list)
    new_failures: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    unchanged_failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ValidationReport(ValidationModel):
    status: ValidationStatus
    workspace_status: WorkspaceStatus
    patch_status: PatchApplicationStatus
    baseline_execution: TestRunResult | None = None
    patched_execution: TestRunResult | None = None
    resolved_failures: list[str] = Field(default_factory=list)
    new_failures: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    unchanged_failures: list[str] = Field(default_factory=list)
    comparison_status: ComparisonStatus = ComparisonStatus.NOT_COMPARABLE
    excluded_directories: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    workspace_orphaned: bool = False
    execution_output_policy: str = "omitted"
    error: str | None = None
