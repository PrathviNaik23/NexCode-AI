from intelligence.bug_engine.models import BugCategory, BugConfidence, BugFinding, BugSeverity
from intelligence.security_engine.models import SecurityCategory, SecurityConfidence, SecurityFinding, SecuritySeverity
from intelligence.test_engine import (
    TestConfidence,
    TestGapSeverity,
    analyze_test_file,
    analyze_test_gaps,
    analyze_test_sources,
)


def test_directly_tested_function_and_untested_public_function_are_distinguished():
    project = {"app/user.py": """def create_user(): return True
def delete_user(user_id): return False
def _internal(): pass
"""}
    tests = analyze_test_file(
        "from app.user import create_user\ndef test_create(): create_user()\n",
        "tests/test_user.py", project_sources=project,
    ).tests
    gaps = analyze_test_gaps(project, tests, affected_modules=["app.user"])
    scenarios = {gap.scenario for gap in gaps}
    assert "exercise public function create_user" not in scenarios
    assert "exercise public function delete_user" in scenarios
    assert all("coverage" not in gap.reason.lower() for gap in gaps)


def test_affected_module_and_function_without_tests_produce_conservative_gaps():
    project = {"app/auth.py": "def login(user): return user\n"}
    gaps = analyze_test_gaps(project, [], affected_modules=["app.auth"])
    assert len(gaps) == 1
    assert gaps[0].confidence is TestConfidence.MEDIUM
    assert "No discovered test" in gaps[0].reason


def test_explicit_raise_and_validation_guard_infer_limited_scenarios():
    project = {"app/auth.py": """def login(username):
    if not username:
        raise ValueError("username required")
    return username
"""}
    tests = analyze_test_file(
        "from app.auth import login\ndef test_login(): login('user')\n",
        "tests/test_auth.py", project_sources=project,
    ).tests
    gaps = analyze_test_gaps(project, tests, affected_modules=["app.auth"])
    assert {gap.scenario for gap in gaps} == {
        "verify the ValueError error path", "verify validation/error behavior for username"
    }
    # A source-level raise is concrete evidence for a scenario, but test-name
    # matching cannot establish whether an existing test already exercises it.
    assert all(gap.confidence is TestConfidence.LOW for gap in gaps)


def test_bug_and_security_findings_create_location_gaps_when_no_targeted_test():
    project = {"app/file.py": "def run(): pass\n"}
    bug = BugFinding(
        rule_id="PY001", severity=BugSeverity.HIGH, category=BugCategory.CORRECTNESS,
        message="bug", relative_file_path="app/file.py", line_number=1,
        column_offset=0, confidence=BugConfidence.HIGH, symbol_name="run",
    )
    security = SecurityFinding(
        rule_id="SEC001", severity=SecuritySeverity.CRITICAL, category=SecurityCategory.CODE_EXECUTION,
        message="security", relative_file_path="app/file.py", line_number=1,
        column_offset=0, confidence=SecurityConfidence.HIGH,
    )
    gaps = analyze_test_gaps(project, [], findings=[bug, security])
    assert len(gaps) == 3  # One public-function gap plus one gap per finding.
    finding_gaps = [gap for gap in gaps if gap.scenario.startswith("exercise behavior")]
    assert len(finding_gaps) == 2
    assert all(gap.scenario.startswith("exercise behavior at finding location") for gap in finding_gaps)
    assert all(gap.severity is TestGapSeverity.HIGH for gap in finding_gaps)


def test_analysis_integration_preserves_impact_and_finding_relevance():
    result = analyze_test_sources(
        {"tests/test_auth.py": "from app.auth import login\ndef test_login(): login('x')\n"},
        "/repo",
        project_sources={"app/auth.py": "def login(user): return user\ndef logout(): pass\n"},
        affected_modules=["app.auth"],
    )
    assert result.relevant_tests
    assert any(gap.target.function_name == "app.auth.logout" for gap in result.coverage_gaps)
