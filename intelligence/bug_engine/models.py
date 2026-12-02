"""Strict structured findings emitted by static bug analysis."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BugModel(BaseModel):
    """Shared strict validation configuration for bug analysis models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class BugSeverity(StrEnum):
    """Impact severity assigned to a static finding."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BugCategory(StrEnum):
    """Broad defect or maintainability classification."""

    CORRECTNESS = "correctness"
    EXCEPTION_HANDLING = "exception_handling"
    CODE_QUALITY = "code_quality"
    MAINTAINABILITY = "maintainability"
    SECURITY = "security"
    PERFORMANCE = "performance"
    PYTHON_BEST_PRACTICE = "python_best_practice"


class BugConfidence(StrEnum):
    """Static certainty, independent from finding severity."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BugFinding(BugModel):
    """One rule finding with stable source location and supporting evidence."""

    rule_id: str = Field(..., min_length=1)
    severity: BugSeverity
    category: BugCategory
    message: str = Field(..., min_length=1)
    relative_file_path: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1)
    column_offset: int = Field(..., ge=0)
    evidence: str | None = None
    confidence: BugConfidence
    end_line_number: int | None = Field(default=None, ge=1)
    end_column_offset: int | None = Field(default=None, ge=0)
    symbol_name: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_location_and_text(self) -> BugFinding:
        if not self.rule_id.strip() or not self.message.strip() or not self.relative_file_path.strip():
            raise ValueError("rule_id, message, and relative_file_path cannot be blank")
        if self.end_line_number is not None and self.end_line_number < self.line_number:
            raise ValueError("end_line_number cannot precede line_number")
        return self


class BugAnalysis(BugModel):
    """Analysis results for a caller-selected repository source collection."""

    repository_path: str = Field(..., min_length=1)
    findings: list[BugFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_order(self) -> BugAnalysis:
        if not self.repository_path.strip():
            raise ValueError("repository_path cannot be blank")
        sort_key = lambda item: (
            item.relative_file_path,
            item.line_number,
            item.column_offset,
            item.rule_id,
            item.message,
        )
        if self.findings != sorted(self.findings, key=sort_key):
            raise ValueError("findings must be in deterministic source order")
        return self

    @property
    def total_findings(self) -> int:
        """Number of emitted findings."""
        return len(self.findings)

    @property
    def findings_by_severity(self) -> dict[BugSeverity, int]:
        """Counts for all severities, including those with no findings."""
        counts = {severity: 0 for severity in BugSeverity}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts

    @property
    def findings_by_category(self) -> dict[BugCategory, int]:
        """Counts for all categories, including those with no findings."""
        counts = {category: 0 for category in BugCategory}
        for finding in self.findings:
            counts[finding.category] += 1
        return counts
