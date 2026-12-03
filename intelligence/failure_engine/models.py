"""Strict data models for deterministic test failure diagnosis."""
from __future__ import annotations

from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FailureModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class FailureType(StrEnum):
    APPLICATION_FAILURE = "application_failure"
    TEST_FAILURE = "test_failure"
    DEPENDENCY_FAILURE = "dependency_failure"
    ENVIRONMENT_FAILURE = "environment_failure"
    TIMEOUT_FAILURE = "timeout_failure"
    COLLECTION_FAILURE = "collection_failure"
    UNKNOWN_FAILURE = "unknown_failure"


class FailureAnalysisStatus(StrEnum):
    LIKELY_ROOT_CAUSE = "likely_root_cause"
    POSSIBLE_ROOT_CAUSE = "possible_root_cause"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TEST_FAILURE = "test_failure"
    ENVIRONMENT_FAILURE = "environment_failure"
    DEPENDENCY_FAILURE = "dependency_failure"
    TIMEOUT_FAILURE = "timeout_failure"
    COLLECTION_FAILURE = "collection_failure"
    UNKNOWN_FAILURE = "unknown_failure"


class FailureEvidenceType(StrEnum):
    TRACEBACK_LOCATION = "traceback_location"
    FAILING_TEST = "failing_test"
    DIRECT_DEPENDENCY = "direct_dependency"
    TRANSITIVE_DEPENDENCY = "transitive_dependency"
    IMPACTED_MODULE = "impacted_module"
    FUNCTION_REFERENCE = "function_reference"
    CLASS_REFERENCE = "class_reference"
    CHANGED_CODE = "changed_code"
    ASSERTION_FAILURE = "assertion_failure"
    EXCEPTION_TYPE = "exception_type"
    SOURCE_CONTEXT = "source_context"


class FailureConfidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class FailureLocation(FailureModel):
    file_path: str = Field(min_length=1)
    line_number: int = Field(ge=1)
    function_name: str | None = None
    class_name: str | None = None
    source_line: str | None = None
    module_name: str | None = None


class TracebackFrame(FailureModel):
    file_path: str = Field(min_length=1)
    line_number: int = Field(ge=1)
    function_name: str | None = None
    code_line: str | None = None
    module_name: str | None = None


class TracebackInfo(FailureModel):
    exception_type: str | None = None
    exception_message: str | None = None
    frames: list[TracebackFrame] = Field(default_factory=list)
    raw_traceback: str = ""
    parser_confidence: FailureConfidence


class FailureEvidence(FailureModel):
    evidence_type: FailureEvidenceType
    description: str = Field(min_length=1)
    source: str = Field(min_length=1)
    weight: int = Field(ge=0, le=100)
    confidence: FailureConfidence


class ChangedCodeLocation(FailureModel):
    file_path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_range(self) -> ChangedCodeLocation:
        if self.end_line < self.start_line:
            raise ValueError("end_line must not precede start_line")
        return self


class RootCauseCandidate(FailureModel):
    file_path: str = Field(min_length=1)
    line_number: int | None = Field(default=None, ge=1)
    module_name: str | None = None
    function_name: str | None = None
    class_name: str | None = None
    score: int = Field(ge=0, le=100)
    confidence: FailureConfidence
    evidence: list[FailureEvidence] = Field(default_factory=list)
    explanation: str = Field(min_length=1)


class FailureAnalysis(FailureModel):
    status: FailureAnalysisStatus
    failure_type: FailureType
    test_id: str | None = None
    traceback: TracebackInfo
    candidates: list[RootCauseCandidate] = Field(default_factory=list)
    primary_candidate: RootCauseCandidate | None = None
    confidence: FailureConfidence
    explanation: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_candidates(self) -> FailureAnalysis:
        key = lambda item: (-item.score, item.file_path, item.line_number or 0, item.function_name or "")
        if self.candidates != sorted(self.candidates, key=key):
            raise ValueError("candidates must be ordered by score and stable location")
        if self.primary_candidate is not None and (
            not self.candidates or self.primary_candidate != self.candidates[0]
        ):
            raise ValueError("primary_candidate must be the first ranked candidate")
        return self
