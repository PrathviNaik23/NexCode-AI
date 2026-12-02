import pytest
from pydantic import ValidationError

from intelligence.security_engine import (
    SecurityAnalysis,
    SecurityCategory,
    SecurityConfidence,
    SecurityFinding,
    SecuritySeverity,
)


def make_finding(**overrides):
    values = {
        "rule_id": "SEC001",
        "severity": SecuritySeverity.HIGH,
        "category": SecurityCategory.CODE_EXECUTION,
        "message": "Dynamic evaluation pattern detected.",
        "relative_file_path": "src/main.py",
        "line_number": 3,
        "column_offset": 4,
        "evidence": "eval(value)",
        "confidence": SecurityConfidence.HIGH,
        "remediation": "Prefer safe parsing.",
    }
    values.update(overrides)
    return SecurityFinding(**values)


def test_security_finding_strict_validation_and_location_bounds():
    result = make_finding(end_line_number=4, end_column_offset=8, symbol_name="value")
    assert result.rule_id == "SEC001"
    for invalid in (
        {"severity": "high"}, {"category": "code_execution"},
        {"confidence": "high"}, {"line_number": 0},
        {"column_offset": -1}, {"extra": 1},
    ):
        with pytest.raises(ValidationError):
            make_finding(**invalid)


def test_security_finding_rejects_bad_enum_values_and_blank_remediation():
    for key in ("severity", "category", "confidence"):
        with pytest.raises(ValidationError):
            make_finding(**{key: "INVALID"})
    with pytest.raises(ValidationError, match="non-empty"):
        make_finding(remediation=" ")
    with pytest.raises(ValidationError, match="precede"):
        make_finding(line_number=4, end_line_number=2)


def test_security_analysis_has_deterministic_summaries():
    finding = make_finding()
    analysis = SecurityAnalysis(repository_path="/repo", findings=[finding])
    assert analysis.total_findings == 1
    assert analysis.findings_by_severity[SecuritySeverity.HIGH] == 1
    assert analysis.findings_by_category[SecurityCategory.CODE_EXECUTION] == 1
    with pytest.raises(ValidationError, match="sorted"):
        SecurityAnalysis(repository_path="/repo", findings=[
            make_finding(relative_file_path="z.py"),
            make_finding(relative_file_path="a.py"),
        ])
