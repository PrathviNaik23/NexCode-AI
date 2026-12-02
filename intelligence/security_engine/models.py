"""Strict security finding and analysis result models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SecurityModel(BaseModel):
    """Shared strict Pydantic configuration for security models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class SecuritySeverity(StrEnum):
    """Impact severity of a security-sensitive pattern."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SecurityCategory(StrEnum):
    """Security domain associated with a finding."""

    CODE_EXECUTION = "code_execution"
    COMMAND_INJECTION = "command_injection"
    SQL_INJECTION = "sql_injection"
    PATH_TRAVERSAL = "path_traversal"
    DESERIALIZATION = "deserialization"
    CRYPTOGRAPHY = "cryptography"
    SECRET_EXPOSURE = "secret_exposure"
    FILE_SECURITY = "file_security"
    NETWORK_SECURITY = "network_security"
    AUTHENTICATION = "authentication"
    GENERAL_SECURITY = "general_security"


class SecurityConfidence(StrEnum):
    """Static certainty of the matched pattern, not a probability."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SecurityFinding(SecurityModel):
    """One evidence-backed static security pattern finding."""

    rule_id: str = Field(..., min_length=1)
    severity: SecuritySeverity
    category: SecurityCategory
    message: str = Field(..., min_length=1)
    relative_file_path: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1)
    column_offset: int = Field(..., ge=0)
    evidence: str | None = None
    confidence: SecurityConfidence
    remediation: str | None = None
    end_line_number: int | None = Field(default=None, ge=1)
    end_column_offset: int | None = Field(default=None, ge=0)
    symbol_name: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_finding(self) -> SecurityFinding:
        if not self.rule_id.strip() or not self.message.strip() or not self.relative_file_path.strip():
            raise ValueError("rule_id, message, and relative_file_path cannot be blank")
        if self.evidence is not None and not self.evidence.strip():
            raise ValueError("evidence must be non-empty when provided")
        if self.remediation is not None and not self.remediation.strip():
            raise ValueError("remediation must be non-empty when provided")
        if self.end_line_number is not None and self.end_line_number < self.line_number:
            raise ValueError("end_line_number cannot precede line_number")
        return self


class SecurityAnalysis(SecurityModel):
    """Deterministically ordered security findings for supplied source files."""

    repository_path: str = Field(..., min_length=1)
    findings: list[SecurityFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_results(self) -> SecurityAnalysis:
        if not self.repository_path.strip():
            raise ValueError("repository_path cannot be blank")
        key = lambda item: (
            item.relative_file_path,
            item.line_number,
            item.column_offset,
            item.rule_id,
            item.message,
        )
        if self.findings != sorted(self.findings, key=key):
            raise ValueError("findings must be sorted deterministically")
        return self

    @property
    def total_findings(self) -> int:
        """Total number of security findings."""
        return len(self.findings)

    @property
    def findings_by_severity(self) -> dict[SecuritySeverity, int]:
        """Counts by severity, including zero-count severities."""
        counts = {severity: 0 for severity in SecuritySeverity}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts

    @property
    def findings_by_category(self) -> dict[SecurityCategory, int]:
        """Counts by category, including zero-count categories."""
        counts = {category: 0 for category in SecurityCategory}
        for finding in self.findings:
            counts[finding.category] += 1
        return counts
