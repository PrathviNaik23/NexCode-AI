"""Strict repair plans and unapplied structured candidate patches."""
from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from intelligence.diagnosis_engine.models import EvidenceSource, RootCauseCategory


class RepairModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class RepairActionType(StrEnum):
    MODIFY_FILE = "modify_file"
    ADD_FILE = "add_file"
    DELETE_FILE = "delete_file"


class PatchOperation(StrEnum):
    REPLACE = "replace"
    INSERT = "insert"
    DELETE = "delete"


class PatchValidationStatus(StrEnum):
    VALID = "valid"
    INVALID = "invalid"
    REJECTED = "rejected"


class RepairConfidence(StrEnum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class RepairEvidence(RepairModel):
    evidence_id: str = Field(pattern=r"^E[0-9]{4}$")
    source: EvidenceSource
    summary: str = Field(min_length=1, max_length=300)
    content: str = Field(max_length=1200)
    file_path: str | None = Field(default=None, max_length=500)
    line_number: int | None = Field(default=None, ge=1)
    symbol_name: str | None = Field(default=None, max_length=300)
    redacted: bool = False
    truncated: bool = False

    @field_validator("file_path")
    @classmethod
    def safe_path(cls, value: str | None) -> str | None:
        return validate_relative_path(value, optional=True)


class RepairLocation(RepairModel):
    file_path: str = Field(min_length=1, max_length=500)
    line_number: int | None = Field(default=None, ge=1)
    symbol_name: str | None = Field(default=None, max_length=300)

    @field_validator("file_path")
    @classmethod
    def safe_path(cls, value: str) -> str:
        return validate_relative_path(value)


class RepairAction(RepairModel):
    action_id: str = Field(pattern=r"^A[0-9]{3}$")
    action_type: RepairActionType
    file_path: str = Field(min_length=1, max_length=500)
    locations: list[RepairLocation] = Field(default_factory=list, max_length=32)
    intended_change: str = Field(min_length=1, max_length=1200)
    reason_for_change: str = Field(min_length=1, max_length=1200)
    expected_behavior: str = Field(min_length=1, max_length=1200)
    recommended_tests: list[str] = Field(default_factory=list, max_length=32)
    evidence_references: list[str] = Field(min_length=1, max_length=64)

    @field_validator("file_path")
    @classmethod
    def safe_path(cls, value: str) -> str:
        return validate_relative_path(value)

    @model_validator(mode="after")
    def locations_match_action_file(self) -> RepairAction:
        if any(item.file_path != self.file_path for item in self.locations):
            raise ValueError("action locations must belong to action file_path")
        if self.recommended_tests != sorted(set(self.recommended_tests)):
            raise ValueError("recommended_tests must be unique and sorted")
        if self.evidence_references != sorted(set(self.evidence_references)):
            raise ValueError("evidence_references must be unique and sorted")
        return self


class RepairPlan(RepairModel):
    plan_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnosis_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    repository_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    root_cause_category: RootCauseCategory
    root_cause: str = Field(min_length=1, max_length=1200)
    affected_files: list[str] = Field(min_length=1, max_length=64)
    affected_locations: list[RepairLocation] = Field(min_length=1, max_length=64)
    intended_change: str = Field(min_length=1, max_length=1600)
    reason_for_change: str = Field(min_length=1, max_length=1200)
    expected_behavior: str = Field(min_length=1, max_length=1600)
    recommended_tests: list[str] = Field(min_length=1, max_length=64)
    confidence: RepairConfidence
    evidence_references: list[str] = Field(min_length=1, max_length=64)
    actions: list[RepairAction] = Field(min_length=1, max_length=64)

    @field_validator("affected_files")
    @classmethod
    def safe_files(cls, value: list[str]) -> list[str]:
        for path in value:
            validate_relative_path(path)
        if value != sorted(set(value)):
            raise ValueError("affected_files must be unique and sorted")
        return value

    @model_validator(mode="after")
    def validate_plan(self) -> RepairPlan:
        location_keys = [_location_key(item) for item in self.affected_locations]
        if location_keys != sorted(set(location_keys)):
            raise ValueError("affected_locations must be unique and sorted")
        if self.recommended_tests != sorted(set(self.recommended_tests)):
            raise ValueError("recommended_tests must be unique and sorted")
        if self.evidence_references != sorted(set(self.evidence_references)):
            raise ValueError("evidence_references must be unique and sorted")
        if sorted({item.file_path for item in self.actions}) != self.affected_files:
            raise ValueError("actions must cover every affected file exactly once")
        if len({item.file_path for item in self.actions}) != len(self.actions):
            raise ValueError("a plan can contain only one action per file")
        if [item.file_path for item in self.actions] != self.affected_files:
            raise ValueError("actions must be ordered by affected file path")
        if any(item.file_path not in self.affected_files for item in self.affected_locations):
            raise ValueError("affected locations must refer to affected files")
        if any(not set(item.evidence_references) <= set(self.evidence_references) for item in self.actions):
            raise ValueError("action evidence references must be included in plan evidence")
        return self


class RepairRequest(RepairModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan: RepairPlan
    evidence: list[RepairEvidence] = Field(min_length=1, max_length=64)
    allowed_files: list[str] = Field(min_length=1, max_length=64)
    evidence_truncated: bool = False
    truncated_evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    redacted_evidence_ids: list[str] = Field(default_factory=list, max_length=64)

    @field_validator("allowed_files")
    @classmethod
    def safe_allowed_files(cls, value: list[str]) -> list[str]:
        for path in value:
            validate_relative_path(path)
        if value != sorted(set(value)):
            raise ValueError("allowed_files must be unique and sorted")
        return value

    @model_validator(mode="after")
    def validate_boundary(self) -> RepairRequest:
        if self.allowed_files != self.plan.affected_files:
            raise ValueError("allowed_files must exactly match the validated repair plan")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if evidence_ids != sorted(set(evidence_ids)):
            raise ValueError("repair evidence must be unique and ordered by ID")
        if self.evidence_truncated != bool(self.truncated_evidence_ids):
            raise ValueError("evidence_truncated must reflect truncated evidence IDs")
        if self.truncated_evidence_ids != sorted(set(self.truncated_evidence_ids)):
            raise ValueError("truncated evidence IDs must be unique and sorted")
        if self.redacted_evidence_ids != sorted(set(self.redacted_evidence_ids)):
            raise ValueError("redacted evidence IDs must be unique and sorted")
        if not set((*self.truncated_evidence_ids, *self.redacted_evidence_ids)) <= set(evidence_ids):
            raise ValueError("evidence metadata must reference supplied evidence")
        if not set(self.plan.evidence_references) <= set(evidence_ids):
            raise ValueError("repair plan references evidence absent from the request")
        return self


class PatchHunk(RepairModel):
    operation: PatchOperation
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    expected_text: str = Field(default="", max_length=8000)
    replacement_text: str = Field(default="", max_length=8000)
    context_before: str = Field(default="", max_length=1000)
    context_after: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def validate_hunk(self) -> PatchHunk:
        if any("\x00" in value for value in (
            self.expected_text, self.replacement_text, self.context_before, self.context_after,
        )):
            raise ValueError("patch hunk text cannot contain NUL")
        if self.end_line < self.start_line:
            raise ValueError("end_line cannot precede start_line")
        if self.operation is PatchOperation.INSERT:
            if self.start_line != self.end_line or self.expected_text or not self.replacement_text:
                raise ValueError("insert hunks need one insertion line, empty expected_text, and replacement_text")
            if not (self.context_before or self.context_after):
                raise ValueError("insert hunks require at least one exact context anchor")
        elif self.operation is PatchOperation.REPLACE:
            if not self.expected_text or not self.replacement_text:
                raise ValueError("replace hunks require expected_text and replacement_text")
        elif self.operation is PatchOperation.DELETE:
            if not self.expected_text or self.replacement_text:
                raise ValueError("delete hunks require expected_text and no replacement_text")
        return self


class PatchFile(RepairModel):
    file_path: str = Field(min_length=1, max_length=500)
    operation: RepairActionType
    expected_original_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_original_content: str | None = Field(default=None, max_length=12000)
    hunks: list[PatchHunk] = Field(default_factory=list, max_length=64)
    new_file_content: str | None = Field(default=None, max_length=20000)

    @field_validator("file_path")
    @classmethod
    def safe_path(cls, value: str) -> str:
        return validate_relative_path(value)

    @model_validator(mode="after")
    def validate_operation_shape(self) -> PatchFile:
        if self.expected_original_sha256 is not None and self.expected_original_content is not None:
            raise ValueError("provide expected_original_sha256 or expected_original_content, not both")
        if self.operation is RepairActionType.MODIFY_FILE:
            if not self.hunks or self.new_file_content is not None:
                raise ValueError("modify_file requires hunks and cannot include new_file_content")
        elif self.operation is RepairActionType.ADD_FILE:
            if self.expected_original_sha256 or self.expected_original_content is not None or self.hunks:
                raise ValueError("add_file cannot declare an existing original or hunks")
            if self.new_file_content is None or not self.new_file_content:
                raise ValueError("add_file requires new_file_content")
            if "\x00" in self.new_file_content:
                raise ValueError("new_file_content cannot contain NUL")
        elif self.operation is RepairActionType.DELETE_FILE:
            if not (self.expected_original_sha256 or self.expected_original_content is not None):
                raise ValueError("delete_file requires expected original content or hash")
            if self.hunks or self.new_file_content is not None:
                raise ValueError("delete_file cannot contain hunks or new_file_content")
        if self.hunks:
            hunk_keys = [(item.start_line, item.end_line, item.operation.value) for item in self.hunks]
            if hunk_keys != sorted(hunk_keys):
                raise ValueError("patch hunks must be ordered by line range")
            occupied: list[tuple[int, int]] = []
            for hunk in sorted(self.hunks, key=lambda item: (item.start_line, item.end_line)):
                if hunk.operation is not PatchOperation.INSERT:
                    occupied.append((hunk.start_line, hunk.end_line))
            for previous, current in zip(occupied, occupied[1:]):
                if current[0] <= previous[1]:
                    raise ValueError("patch hunks cannot overlap")
        return self


class GeneratedPatch(RepairModel):
    patch_id: str = Field(min_length=1, max_length=100)
    plan_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnosis_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    summary: str = Field(min_length=1, max_length=1000)
    files: list[PatchFile] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique_paths(self) -> GeneratedPatch:
        paths = [item.file_path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("patch file paths must be unique")
        if paths != sorted(paths):
            raise ValueError("patch files must be ordered by path")
        return self


class PatchValidationResult(RepairModel):
    status: PatchValidationStatus
    reasons: list[str] = Field(default_factory=list, max_length=64)
    validated_files: list[str] = Field(default_factory=list, max_length=32)
    original_hashes: dict[str, str] = Field(default_factory=dict, max_length=32)
    applied: Literal[False] = False

    @model_validator(mode="after")
    def valid_status_has_no_reasons(self) -> PatchValidationResult:
        if (self.status is PatchValidationStatus.VALID) != (not self.reasons):
            raise ValueError("valid results need no reasons; invalid or rejected results need reasons")
        if self.validated_files != sorted(set(self.validated_files)):
            raise ValueError("validated_files must be unique and sorted")
        return self


class RepairResult(RepairModel):
    plan: RepairPlan
    generated_patch: GeneratedPatch | None = None
    candidate_patch: GeneratedPatch | None = None
    validation: PatchValidationResult

    @model_validator(mode="after")
    def candidate_only_when_valid(self) -> RepairResult:
        if (self.validation.status is PatchValidationStatus.VALID) != (self.candidate_patch is not None):
            raise ValueError("candidate_patch is present only after valid patch validation")
        if self.generated_patch is not None and self.generated_patch.plan_id != self.plan.plan_id:
            raise ValueError("generated patch must match repair plan")
        if self.generated_patch is not None and self.generated_patch.diagnosis_id != self.plan.diagnosis_id:
            raise ValueError("generated patch must match diagnosis")
        if self.candidate_patch is not None and self.candidate_patch != self.generated_patch:
            raise ValueError("validated candidate must be the same patch that was generated")
        return self


def validate_relative_path(value: str | None, *, optional: bool = False) -> str | None:
    """Reject traversal, absolute, non-normalized, and cross-platform paths."""
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value or ":" in value:
        raise ValueError("patch paths must be non-empty normalized POSIX relative paths")
    win = PureWindowsPath(value)
    path = PurePosixPath(value)
    if path.is_absolute() or win.is_absolute() or win.drive:
        raise ValueError("absolute patch paths are forbidden")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("patch paths must be normalized and cannot traverse")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if any(part.endswith((".", " ")) or part.split(".", 1)[0].upper() in reserved
           for part in value.split("/")):
        raise ValueError("patch path contains a name that is unsafe on Windows")
    if not re.fullmatch(r"[^\x00]+", value):
        raise ValueError("patch paths cannot contain NUL")
    return value


def _location_key(value: RepairLocation) -> tuple[str, int, str]:
    return value.file_path, value.line_number or 0, value.symbol_name or ""
