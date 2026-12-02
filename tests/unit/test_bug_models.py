import pytest
from pydantic import ValidationError

from intelligence.bug_engine import (
    BugAnalysis,
    BugCategory,
    BugConfidence,
    BugFinding,
    BugSeverity,
)


def finding(**overrides):
    values = {
        "rule_id": "PY001",
        "severity": BugSeverity.MEDIUM,
        "category": BugCategory.EXCEPTION_HANDLING,
        "message": "Bare except.",
        "relative_file_path": "src/main.py",
        "line_number": 2,
        "column_offset": 0,
        "evidence": "except:",
        "confidence": BugConfidence.HIGH,
    }
    values.update(overrides)
    return BugFinding(**values)


def test_bug_finding_strict_fields_and_valid_location():
    result = finding(end_line_number=3, end_column_offset=8, symbol_name="run")
    assert result.rule_id == "PY001"
    for invalid in (
        {"severity": "medium"},
        {"category": "exception_handling"},
        {"confidence": "high"},
        {"line_number": 0},
        {"column_offset": -1},
        {"unexpected": True},
    ):
        with pytest.raises(ValidationError):
            finding(**invalid)


def test_bug_finding_rejects_invalid_enum_values_and_reversed_range():
    with pytest.raises(ValidationError):
        finding(severity="INVALID")
    with pytest.raises(ValidationError):
        finding(category="INVALID")
    with pytest.raises(ValidationError):
        finding(confidence="INVALID")
    with pytest.raises(ValidationError, match="precede"):
        finding(line_number=5, end_line_number=4)


def test_bug_analysis_summary_and_sorted_requirement():
    first = finding()
    analysis = BugAnalysis(repository_path="/repo", findings=[first])
    assert analysis.total_findings == 1
    assert analysis.findings_by_severity[BugSeverity.MEDIUM] == 1
    assert analysis.findings_by_category[BugCategory.EXCEPTION_HANDLING] == 1
    with pytest.raises(ValidationError, match="deterministic"):
        BugAnalysis(repository_path="/repo", findings=[
            finding(relative_file_path="z.py"), finding(relative_file_path="a.py")
        ])
