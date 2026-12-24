"""Strict Pydantic models for changed-code analysis and completeness reporting."""
from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from intelligence.ast_engine.models import ModuleInfo, SyntaxErrorInfo
from intelligence.dependency_engine.models import DependencyGraphInfo
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.repair_engine.models import validate_relative_path
from intelligence.test_engine.models import TestRelevanceInfo


class ChangedCodeError(ValueError):
    """Base error for invalid changed-code analysis inputs or security violations."""


class ChangedCodeSecurityError(ChangedCodeError):
    """Raised when a path escapes the repository or violates safety rules."""


class ChangedCodeLimitError(ChangedCodeError):
    """Raised when diff or source inputs exceed configured safety limits."""


class ChangedCodeModel(BaseModel):
    """Shared strict validation configuration for changed-code models."""

    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False


class FileChangeStatus(StrEnum):
    """Normalized file change category from a unified diff or PR metadata."""

    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"
    COPIED = "copied"


class PatchCompleteness(StrEnum):
    """Completeness status for one file's unified diff."""

    COMPLETE = "complete"
    MISSING = "missing"
    BINARY = "binary"
    TRUNCATED = "truncated"
    MALFORMED = "malformed"


class ChangedSymbolKind(StrEnum):
    """AST-level category for a changed Python construct."""

    FUNCTION = "function"
    ASYNC_FUNCTION = "async_function"
    CLASS = "class"
    METHOD = "method"
    ASYNC_METHOD = "async_method"
    NESTED_FUNCTION = "nested_function"
    ASYNC_NESTED_FUNCTION = "async_nested_function"
    TOP_LEVEL_STATEMENT = "top_level_statement"


class AnalysisCompleteness(StrEnum):
    """Overall completeness of a changed-code analysis report."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class AnalysisWarningKind(StrEnum):
    """Structured diagnostic category for incomplete or skipped analysis."""

    MISSING_PATCH = "missing_patch"
    BINARY_FILE = "binary_file"
    TRUNCATED_PATCH = "truncated_patch"
    MALFORMED_PATCH = "malformed_patch"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    MISSING_SOURCE = "missing_source"
    SYMLINK_SKIPPED = "symlink_skipped"
    SOURCE_TOO_LARGE = "source_too_large"
    SYNTAX_ERROR = "syntax_error"
    UNKNOWN_IMPACT_MODULE = "unknown_impact_module"
    TEST_ANALYSIS_ISSUE = "test_analysis_issue"


class ChangedCodeLimits(ChangedCodeModel):
    """Bounded size and count limits enforced on diffs and repository sources."""

    max_patch_bytes: int = Field(default=512_000, ge=1, le=20_000_000)
    max_total_patch_bytes: int = Field(default=5_000_000, ge=1, le=100_000_000)
    max_hunks_per_file: int = Field(default=1_000, ge=1, le=50_000)
    max_diff_lines_per_file: int = Field(default=20_000, ge=1, le=500_000)
    max_source_file_bytes: int = Field(default=2_000_000, ge=1, le=50_000_000)
    max_total_source_bytes: int = Field(default=30_000_000, ge=1, le=200_000_000)
    max_files: int = Field(default=1_000, ge=1, le=20_000)


def _check_sorted_positive_lines(values: list[int], label: str) -> list[int]:
    if any(line < 1 for line in values):
        raise ValueError(f"{label} must contain positive 1-based line numbers")
    if values != sorted(set(values)):
        raise ValueError(f"{label} must be unique and sorted")
    return values


def _check_sorted_ranges(
    ranges: list[tuple[int, int]], label: str
) -> list[tuple[int, int]]:
    for start, end in ranges:
        if start < 1 or end < start:
            raise ValueError(f"{label} must contain valid positive 1-based ranges")
    if ranges != sorted(set(ranges)):
        raise ValueError(f"{label} must be unique and sorted")
    return ranges


class DiffHunk(ChangedCodeModel):
    """One parsed unified diff hunk with 1-based changed line coordinates."""

    old_start: int = Field(..., ge=0)
    old_count: int = Field(..., ge=0)
    new_start: int = Field(..., ge=0)
    new_count: int = Field(..., ge=0)
    header: str = Field(..., min_length=1)
    context_symbol: str | None = None
    added_lines: list[int] = Field(default_factory=list)
    deleted_lines: list[int] = Field(default_factory=list)
    context_lines: list[int] = Field(default_factory=list)
    deletion_anchors: list[int] = Field(default_factory=list)
    no_newline_at_eof: bool = False
    truncated: bool = False

    @field_validator("added_lines", "deleted_lines", "context_lines", "deletion_anchors")
    @classmethod
    def validate_lines(cls, value: list[int], info) -> list[int]:
        return _check_sorted_positive_lines(value, info.field_name)


class ParsedFileDiff(ChangedCodeModel):
    """Parsed unified diff and normalized path metadata for a single file."""

    file_path: str = Field(..., min_length=1)
    previous_file_path: str | None = Field(default=None, min_length=1)
    status: FileChangeStatus
    patch_completeness: PatchCompleteness
    is_binary: bool = False
    hunks: list[DiffHunk] = Field(default_factory=list)
    added_lines: list[int] = Field(default_factory=list)
    deleted_lines: list[int] = Field(default_factory=list)
    deletion_anchors: list[int] = Field(default_factory=list)
    modified_line_ranges: list[tuple[int, int]] = Field(default_factory=list)
    old_line_ranges: list[tuple[int, int]] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validated = validate_relative_path(value)
        assert validated is not None
        return validated

    @field_validator("previous_file_path")
    @classmethod
    def validate_previous_path(cls, value: str | None) -> str | None:
        return validate_relative_path(value, optional=True)

    @field_validator("added_lines", "deleted_lines", "deletion_anchors")
    @classmethod
    def validate_line_lists(cls, value: list[int], info) -> list[int]:
        return _check_sorted_positive_lines(value, info.field_name)

    @field_validator("modified_line_ranges", "old_line_ranges")
    @classmethod
    def validate_ranges(cls, value: list[tuple[int, int]], info) -> list[tuple[int, int]]:
        return _check_sorted_ranges(value, info.field_name)


class ChangedSymbol(ChangedCodeModel):
    """One Python symbol or top-level statement intersecting a changed line range."""

    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    qualified_name: str = Field(..., min_length=1)
    kind: ChangedSymbolKind
    line_number: int = Field(..., ge=1)
    end_line_number: int = Field(..., ge=1)
    parent_name: str | None = Field(default=None, min_length=1)
    changed_lines: list[int] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validated = validate_relative_path(value)
        assert validated is not None
        return validated

    @field_validator("changed_lines")
    @classmethod
    def validate_changed_lines(cls, value: list[int]) -> list[int]:
        return _check_sorted_positive_lines(value, "changed_lines")

    @model_validator(mode="after")
    def validate_span(self) -> ChangedSymbol:
        if self.end_line_number < self.line_number:
            raise ValueError("end_line_number cannot precede line_number")
        return self


class FileSymbolAnalysis(ChangedCodeModel):
    """AST-based changed symbol identification for one Python file."""

    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    status: FileChangeStatus
    patch_completeness: PatchCompleteness
    analyzed: bool
    source_side: Literal["head", "base", "none"]
    changed_symbols: list[ChangedSymbol] = Field(default_factory=list)
    module_info: ModuleInfo | None = None
    syntax_error: SyntaxErrorInfo | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validated = validate_relative_path(value)
        assert validated is not None
        return validated


class AnalysisWarning(ChangedCodeModel):
    """Structured warning explaining incomplete or skipped analysis."""

    kind: AnalysisWarningKind
    file_path: str | None = Field(default=None, min_length=1)
    message: str = Field(..., min_length=1)

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str | None) -> str | None:
        return validate_relative_path(value, optional=True)


class ChangedFileReport(ChangedCodeModel):
    """Per-file diff, symbol, and completeness summary in a PR analysis."""

    file_path: str = Field(..., min_length=1)
    previous_file_path: str | None = Field(default=None, min_length=1)
    module_name: str | None = Field(default=None, min_length=1)
    status: FileChangeStatus
    patch_completeness: PatchCompleteness
    is_binary: bool = False
    is_python: bool = False
    added_lines: list[int] = Field(default_factory=list)
    deleted_lines: list[int] = Field(default_factory=list)
    changed_symbols: list[ChangedSymbol] = Field(default_factory=list)
    analyzed: bool = False
    warnings: list[str] = Field(default_factory=list)

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validated = validate_relative_path(value)
        assert validated is not None
        return validated

    @field_validator("previous_file_path")
    @classmethod
    def validate_previous_path(cls, value: str | None) -> str | None:
        return validate_relative_path(value, optional=True)

    @field_validator("added_lines", "deleted_lines")
    @classmethod
    def validate_line_lists(cls, value: list[int], info) -> list[int]:
        return _check_sorted_positive_lines(value, info.field_name)


class FileImpactSummary(ChangedCodeModel):
    """Dependency impact summary tied to one changed Python module."""

    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    impact: ImpactAnalysis

    @field_validator("file_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validated = validate_relative_path(value)
        assert validated is not None
        return validated


class CompletenessReport(ChangedCodeModel):
    """Explicit accounting of analyzed, skipped, and incomplete artifacts."""

    status: AnalysisCompleteness
    total_files: int = Field(..., ge=0)
    analyzed_python_files: int = Field(..., ge=0)
    skipped_non_python_files: int = Field(..., ge=0)
    incomplete_patch_files: int = Field(..., ge=0)
    missing_source_files: int = Field(..., ge=0)
    syntax_error_files: int = Field(..., ge=0)
    tests_discovered: int = Field(..., ge=0)
    relevant_tests_found: int = Field(..., ge=0)
    warnings_count: int = Field(..., ge=0)


class ChangedCodeAnalysis(ChangedCodeModel):
    """Complete deterministic output of changed-code analysis."""

    repository_root: str | None = None
    pull_request_number: int | None = Field(default=None, ge=1)
    head_sha: str | None = None
    base_sha: str | None = None
    changed_files: list[ChangedFileReport] = Field(default_factory=list)
    changed_symbols: list[ChangedSymbol] = Field(default_factory=list)
    impact_by_module: list[FileImpactSummary] = Field(default_factory=list)
    direct_impacted_modules: list[str] = Field(default_factory=list)
    transitive_impacted_modules: list[str] = Field(default_factory=list)
    dependency_graph: DependencyGraphInfo | None = None
    relevant_tests: list[TestRelevanceInfo] = Field(default_factory=list)
    completeness: CompletenessReport
    warnings: list[AnalysisWarning] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_determinism(self) -> ChangedCodeAnalysis:
        if [item.file_path for item in self.changed_files] != sorted(
            item.file_path for item in self.changed_files
        ):
            raise ValueError("changed_files must be sorted by file_path")
        if len({item.file_path for item in self.changed_files}) != len(self.changed_files):
            raise ValueError("changed_files cannot contain duplicate paths")
        symbol_keys = [
            (item.file_path, item.line_number, item.end_line_number, item.kind.value, item.qualified_name)
            for item in self.changed_symbols
        ]
        if symbol_keys != sorted(symbol_keys):
            raise ValueError("changed_symbols must be sorted deterministically")
        if [item.module_name for item in self.impact_by_module] != sorted(
            item.module_name for item in self.impact_by_module
        ):
            raise ValueError("impact_by_module must be sorted by module_name")
        if self.direct_impacted_modules != sorted(set(self.direct_impacted_modules)):
            raise ValueError("direct_impacted_modules must be unique and sorted")
        if self.transitive_impacted_modules != sorted(set(self.transitive_impacted_modules)):
            raise ValueError("transitive_impacted_modules must be unique and sorted")
        if self.relevant_tests != sorted(
            self.relevant_tests, key=lambda item: (-item.score, item.test_id)
        ):
            raise ValueError("relevant_tests must be sorted by score descending and test_id")
        warning_keys = [(w.kind.value, w.file_path or "", w.message) for w in self.warnings]
        if warning_keys != sorted(warning_keys):
            raise ValueError("warnings must be sorted deterministically")
        if self.completeness.total_files != len(self.changed_files):
            raise ValueError("completeness.total_files must equal len(changed_files)")
        if self.completeness.warnings_count != len(self.warnings):
            raise ValueError("completeness.warnings_count must equal len(warnings)")
        return self
