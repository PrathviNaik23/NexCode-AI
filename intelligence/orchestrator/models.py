
"""Serializable strict models for the unified analysis pipeline."""
from __future__ import annotations

from enum import StrEnum
import math
from typing import ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from intelligence.risk_engine.models import RiskScoringConfig


class OrchestratorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class PipelineStage(StrEnum):
    REPOSITORY_SCAN = "repository_scan"
    AST_ANALYSIS = "ast_analysis"
    FUNCTION_GRAPH_ANALYSIS = "function_graph_analysis"
    DEPENDENCY_ANALYSIS = "dependency_analysis"
    IMPACT_ANALYSIS = "impact_analysis"
    RISK_ANALYSIS = "risk_analysis"
    BUG_ANALYSIS = "bug_analysis"
    SECURITY_ANALYSIS = "security_analysis"
    TEST_INTELLIGENCE = "test_intelligence"
    TEST_EXECUTION = "test_execution"
    FAILURE_ANALYSIS = "failure_analysis"


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PipelineStatus(StrEnum):
    COMPLETED = "completed"
    COMPLETED_WITH_ERRORS = "completed_with_errors"
    FAILED = "failed"


class StageError(OrchestratorModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=500)


class StageResult(OrchestratorModel):
    stage: PipelineStage
    status: StageStatus
    duration_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    output: JsonValue | None = None
    error: StageError | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
    reason: str | None = None

    @model_validator(mode="after")
    def validate_state(self) -> StageResult:
        if self.status is StageStatus.FAILED and self.error is None:
            raise ValueError("failed stages require an error")

        if self.status is not StageStatus.FAILED and self.error is not None:
            raise ValueError("only failed stages may contain an error")

        if self.status is StageStatus.SKIPPED and not self.reason:
            raise ValueError("skipped stages require a reason")

        if list(self.metadata) != sorted(self.metadata):
            raise ValueError("stage metadata keys must be sorted")

        if any(
            isinstance(value, float) and not math.isfinite(value)
            for value in self.metadata.values()
        ):
            raise ValueError("stage metadata numbers must be finite")

        return self


class PipelineRequest(OrchestratorModel):
    repository_root: str = Field(min_length=1)

    changed_module: str | None = Field(default=None, min_length=1)
    changed_file: str | None = Field(default=None, min_length=1)

    changed_functions: list[str] = Field(default_factory=list)
    changed_classes: list[str] = Field(default_factory=list)

    public_api_changed: bool = False

    affected_modules: list[str] = Field(default_factory=list)
    affected_function: str | None = Field(default=None, min_length=1)
    affected_class: str | None = Field(default=None, min_length=1)

    execution_enabled: bool = False
    test_ids: list[str] = Field(default_factory=list)

    timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        le=3600,
    )

    risk_config: RiskScoringConfig | None = None

    @field_validator(
        "changed_functions",
        "changed_classes",
        "affected_modules",
        "test_ids",
    )
    @classmethod
    def stable_nonempty_lists(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("list values must be non-empty")

        if values != sorted(set(values)):
            raise ValueError("list values must be unique and sorted")

        return values

    @model_validator(mode="after")
    def validate_text(self) -> PipelineRequest:
        if not self.repository_root.strip():
            raise ValueError("repository_root cannot be blank")

        for value in (
            self.changed_module,
            self.changed_file,
            self.affected_function,
            self.affected_class,
        ):
            if value is not None and not value.strip():
                raise ValueError("optional identifiers cannot be blank")

        return self


class RepositorySummary(OrchestratorModel):
    project_name: str
    project_path: str
    total_files: int = Field(ge=0)
    languages: dict[str, int] = Field(default_factory=dict)


class ScannedFileInfo(OrchestratorModel):
    name: str
    path: str
    extension: str
    size_bytes: int = Field(ge=0)


class PipelineSummary(OrchestratorModel):
    total_stages: int = Field(ge=0)
    completed: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> PipelineSummary:
        if self.total_stages != self.completed + self.failed + self.skipped:
            raise ValueError(
                "total_stages must equal completed + failed + skipped"
            )

        return self


class PipelineIssue(OrchestratorModel):
    stage: PipelineStage
    code: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=500)


class PipelineReport(OrchestratorModel):
    repository: RepositorySummary | None = None
    repository_root: str = Field(min_length=1)
    status: PipelineStatus
    stages: list[StageResult]
    summary: PipelineSummary
    errors: list[PipelineIssue] = Field(default_factory=list)
    warnings: list[PipelineIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_stage_order_and_counts(self) -> PipelineReport:
        expected = list(PipelineStage)
        actual = [item.stage for item in self.stages]

        if actual != expected:
            raise ValueError(
                "stages must contain every pipeline stage in dependency order"
            )

        if self.summary.total_stages != len(self.stages):
            raise ValueError("summary total_stages must match stages")

        expected_counts = (
            sum(
                item.status is StageStatus.COMPLETED
                for item in self.stages
            ),
            sum(
                item.status is StageStatus.FAILED
                for item in self.stages
            ),
            sum(
                item.status is StageStatus.SKIPPED
                for item in self.stages
            ),
        )

        if (
            self.summary.completed,
            self.summary.failed,
            self.summary.skipped,
        ) != expected_counts:
            raise ValueError(
                "summary stage counts must match stage results"
            )

        scan_failed = (
            self.stages[0].status is StageStatus.FAILED
        )

        expected_status = (
            PipelineStatus.FAILED
            if scan_failed
            else PipelineStatus.COMPLETED_WITH_ERRORS
            if expected_counts[1]
            else PipelineStatus.COMPLETED
        )

        if self.status is not expected_status:
            raise ValueError(
                "pipeline status must match fatal and recoverable stage outcomes"
            )

        if self.errors != sorted(
            self.errors,
            key=lambda item: (
                item.stage.value,
                item.code,
                item.message,
            ),
        ):
            raise ValueError("errors must be sorted deterministically")

        if self.warnings != sorted(
            self.warnings,
            key=lambda item: (
                item.stage.value,
                item.code,
                item.message,
            ),
        ):
            raise ValueError("warnings must be sorted deterministically")

        return self
