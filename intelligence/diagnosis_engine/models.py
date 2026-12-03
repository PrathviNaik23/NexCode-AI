"""Strict structured contracts for evidence-grounded AI diagnosis."""
from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DiagnosisModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class RootCauseCategory(StrEnum):
    LOGIC_ERROR = "logic_error"
    TYPE_ERROR = "type_error"
    RUNTIME_ERROR = "runtime_error"
    SECURITY_ISSUE = "security_issue"
    DEPENDENCY_ISSUE = "dependency_issue"
    CONFIGURATION_ISSUE = "configuration_issue"
    TEST_FAILURE = "test_failure"
    ENVIRONMENT_ISSUE = "environment_issue"
    PERFORMANCE_ISSUE = "performance_issue"
    UNKNOWN = "unknown"


class Confidence(StrEnum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ClaimKind(StrEnum):
    FACT = "fact"
    INFERENCE = "inference"
    UNKNOWN = "unknown"


class EvidenceSource(StrEnum):
    REPOSITORY_METADATA = "repository_metadata"
    AST_FUNCTION = "ast_function"
    DEPENDENCY_EDGE = "dependency_edge"
    IMPACT_RESULT = "impact_result"
    RISK_FACTOR = "risk_factor"
    BUG_FINDING = "bug_finding"
    SECURITY_FINDING = "security_finding"
    RELEVANT_TEST = "relevant_test"
    TEST_GAP = "test_gap"
    TEST_RESULT = "test_result"
    FAILURE_CLASSIFICATION = "failure_classification"
    TRACEBACK_FRAME = "traceback_frame"
    ROOT_CAUSE_CANDIDATE = "root_cause_candidate"
    PIPELINE_STATUS = "pipeline_status"


class DiagnosisLimits(DiagnosisModel):
    max_evidence_items: int = Field(default=64, ge=1, le=256)
    max_chars_per_item: int = Field(default=1200, ge=64, le=10000)
    max_total_evidence_chars: int = Field(default=16000, ge=256, le=100000)
    max_source_context_chars: int = Field(default=500, ge=0, le=4000)
    max_traceback_context_chars: int = Field(default=1200, ge=0, le=8000)
    max_prompt_chars: int = Field(default=24000, ge=512, le=150000)


class DiagnosisEvidence(DiagnosisModel):
    evidence_id: str = Field(pattern=r"^E[0-9]{4}$")
    source: EvidenceSource
    summary: str = Field(min_length=1, max_length=300)
    content: str = Field(max_length=10000)
    file_path: str | None = Field(default=None, max_length=500)
    line_number: int | None = Field(default=None, ge=1)
    symbol_name: str | None = Field(default=None, max_length=300)
    truncated: bool = False
    redacted: bool = False

    @field_validator("file_path")
    @classmethod
    def relative_path_only(cls, value: str | None) -> str | None:
        return _validate_relative_evidence_path(value)


class DiagnosisMetadata(DiagnosisModel):
    evidence_count: int = Field(ge=0)
    source_item_count: int = Field(ge=0)
    omitted_item_count: int = Field(default=0, ge=0)
    truncated_evidence_ids: list[str] = Field(default_factory=list)
    redacted_evidence_ids: list[str] = Field(default_factory=list)
    evidence_truncated: bool = False

    @field_validator("truncated_evidence_ids", "redacted_evidence_ids")
    @classmethod
    def valid_evidence_ids(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"E[0-9]{4}", value) for value in values):
            raise ValueError("metadata evidence IDs must use the E0000 format")
        return values

    @model_validator(mode="after")
    def consistent_counts(self) -> DiagnosisMetadata:
        if self.evidence_truncated != bool(self.omitted_item_count or self.truncated_evidence_ids):
            raise ValueError("evidence_truncated must reflect omitted or truncated evidence")
        if self.truncated_evidence_ids != sorted(set(self.truncated_evidence_ids)):
            raise ValueError("truncated_evidence_ids must be unique and sorted")
        if self.redacted_evidence_ids != sorted(set(self.redacted_evidence_ids)):
            raise ValueError("redacted_evidence_ids must be unique and sorted")
        if self.source_item_count < self.evidence_count + self.omitted_item_count:
            raise ValueError("source_item_count cannot be less than included plus omitted evidence")
        return self


class DiagnosisRequest(DiagnosisModel):
    task: str = Field(default="Diagnose the engineering issue from the supplied evidence.", min_length=1, max_length=1000)
    evidence: list[DiagnosisEvidence] = Field(min_length=1, max_length=256)
    metadata: DiagnosisMetadata

    @model_validator(mode="after")
    def validate_evidence(self) -> DiagnosisRequest:
        ids = [item.evidence_id for item in self.evidence]
        if ids != sorted(set(ids)):
            raise ValueError("evidence must have unique, deterministically ordered IDs")
        if self.metadata.evidence_count != len(self.evidence):
            raise ValueError("metadata evidence_count must match evidence")
        evidence_ids = set(ids)
        if not set(self.metadata.truncated_evidence_ids) <= evidence_ids:
            raise ValueError("truncated evidence metadata must reference included evidence")
        if not set(self.metadata.redacted_evidence_ids) <= evidence_ids:
            raise ValueError("redacted evidence metadata must reference included evidence")
        return self


class EvidenceReference(DiagnosisModel):
    evidence_id: str = Field(pattern=r"^E[0-9]{4}$")
    claim_kind: ClaimKind
    rationale: str = Field(min_length=1, max_length=1000)


class EvidenceLocation(DiagnosisModel):
    file_path: str = Field(min_length=1, max_length=500)
    line_number: int | None = Field(default=None, ge=1)
    symbol_name: str | None = Field(default=None, max_length=300)

    @field_validator("file_path")
    @classmethod
    def relative_path_only(cls, value: str) -> str:
        result = _validate_relative_evidence_path(value)
        assert result is not None
        return result


class DiagnosisFinding(DiagnosisModel):
    statement: str = Field(min_length=1, max_length=1200)
    claim_kind: ClaimKind
    confidence: Confidence
    evidence_references: list[EvidenceReference] = Field(min_length=1, max_length=64)
    locations: list[EvidenceLocation] = Field(default_factory=list, max_length=64)


class RootCause(DiagnosisModel):
    category: RootCauseCategory
    statement: str = Field(min_length=1, max_length=1200)
    claim_kind: ClaimKind
    confidence: Confidence
    evidence_references: list[EvidenceReference] = Field(default_factory=list, max_length=64)
    affected_locations: list[EvidenceLocation] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def supported_or_unknown(self) -> RootCause:
        if self.category is not RootCauseCategory.UNKNOWN and not self.evidence_references:
            raise ValueError("a classified root cause requires evidence references")
        if self.category is RootCauseCategory.UNKNOWN and self.confidence not in {Confidence.VERY_LOW, Confidence.LOW}:
            raise ValueError("unknown root cause confidence must be very_low or low")
        if self.category is not RootCauseCategory.UNKNOWN and self.claim_kind is ClaimKind.UNKNOWN:
            raise ValueError("classified root causes cannot have unknown claim kind")
        return self


class RepairStrategy(DiagnosisModel):
    recommendation: str = Field(min_length=1, max_length=1600)
    evidence_references: list[EvidenceReference] = Field(min_length=1, max_length=64)


class TestStrategy(DiagnosisModel):
    scenario: str = Field(min_length=1, max_length=1000)
    expected_behavior: str = Field(min_length=1, max_length=1000)
    evidence_references: list[EvidenceReference] = Field(min_length=1, max_length=64)


class DiagnosisResult(DiagnosisModel):
    findings: list[DiagnosisFinding] = Field(default_factory=list, max_length=64)
    root_cause: RootCause
    repair_strategy: RepairStrategy
    test_strategy: list[TestStrategy] = Field(default_factory=list, max_length=64)
    limitations: list[str] = Field(default_factory=list, max_length=64)


def _validate_relative_evidence_path(value: str | None) -> str | None:
    if value is None:
        return None
    windows_path = PureWindowsPath(value)
    if (not value.strip() or "\\" in value or PurePosixPath(value).is_absolute()
            or windows_path.is_absolute() or windows_path.drive):
        raise ValueError("evidence paths must be normalized repository-relative POSIX paths")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("evidence paths cannot contain traversal or non-normalized components")
    return value

