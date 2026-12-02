import pytest
from pydantic import ValidationError

from intelligence.test_engine import (
    RelevanceScoreComponent,
    TestAnalysis,
    TestCaseInfo,
    TestConfidence,
    TestFramework,
    TestRelevanceInfo,
    TestRelevanceReason,
    TestTarget,
    TestType,
)


def make_test_case(**overrides):
    values = {
        "test_id": "tests/test_user.py::test_create@L3",
        "file_path": "tests/test_user.py",
        "module_name": "tests.test_user",
        "test_name": "test_create",
        "test_type": TestType.UNIT,
        "framework": TestFramework.PYTEST,
        "line_number": 3,
    }
    values.update(overrides)
    return TestCaseInfo(**values)


def test_strict_test_case_and_enum_validation():
    case = make_test_case()
    assert case.source_available is True
    with pytest.raises(ValidationError):
        make_test_case(framework="pytest")
    with pytest.raises(ValidationError):
        make_test_case(line_number=0)
    with pytest.raises(ValidationError):
        make_test_case(extra=True)
    with pytest.raises(ValidationError):
        make_test_case(test_type="integration")


def test_test_target_and_derived_target_fields():
    target = TestTarget(
        module_name="app.user", file_path="app/user.py",
        function_name="app.user.create_user", confidence=TestConfidence.HIGH,
        line_number=4, end_line_number=9,
    )
    case = make_test_case(targets=[target])
    assert case.target_modules == ["app.user"]
    assert case.target_functions == ["app.user.create_user"]
    with pytest.raises(ValidationError, match="precede"):
        TestTarget(module_name="m", function_name="f", confidence=TestConfidence.HIGH,
                   line_number=9, end_line_number=4)


def test_relevance_score_is_explainable_and_bounded():
    score = RelevanceScoreComponent(
        reason=TestRelevanceReason.DIRECT_TARGET,
        points=55,
        explanation="Direct target match.",
    )
    result = TestRelevanceInfo(
        test_id="test", score=55, reasons=[TestRelevanceReason.DIRECT_TARGET],
        score_breakdown=[score],
    )
    assert result.score == 55
    with pytest.raises(ValidationError, match="capped score"):
        TestRelevanceInfo(test_id="test", score=50, score_breakdown=[score])


def test_analysis_requires_deterministic_test_order():
    one = make_test_case(test_id="z", file_path="z_test.py")
    two = make_test_case(test_id="a", file_path="a_test.py")
    with pytest.raises(ValidationError, match="sorted"):
        TestAnalysis(repository_root="/repo", tests=[one, two])
