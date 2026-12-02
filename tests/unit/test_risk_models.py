import pytest
from pydantic import ValidationError

from intelligence.risk_engine import (
    CodeChange,
    CodeChangeRisk,
    RiskFactor,
    RiskLevel,
    RiskScoringConfig,
    RiskSummary,
)


def test_code_change_is_strict_and_rejects_duplicate_or_blank_signals():
    change = CodeChange(
        changed_module="pkg.mod", changed_functions=["f"], public_api_changed=True
    )
    assert change.changed_functions == ["f"]
    with pytest.raises(ValidationError):
        CodeChange(changed_module="pkg.mod", changed_functions=["f", "f"])
    with pytest.raises(ValidationError):
        CodeChange(changed_module=" ")
    with pytest.raises(ValidationError):
        CodeChange(changed_module="pkg.mod", public_api_changed=1)
    with pytest.raises(ValidationError):
        CodeChange(changed_module="pkg.mod", ignored=True)


def test_risk_factor_and_summary_validate_bounds_and_deterministic_order():
    with pytest.raises(ValidationError):
        RiskFactor(name="bad", score=101.0, weight=0.2, explanation="bad")
    high = RiskFactor(name="z", score=50.0, weight=0.5, explanation="z")
    low = RiskFactor(name="a", score=25.0, weight=0.5, explanation="a")
    summary = RiskSummary(risk_score=37.5, risk_level=RiskLevel.MEDIUM, factors=[low, high])
    assert summary.factors == [low, high]
    with pytest.raises(ValidationError, match="sorted"):
        RiskSummary(risk_score=37.5, risk_level=RiskLevel.MEDIUM, factors=[high, low])


def test_risk_configuration_rejects_invalid_weights_scales_and_thresholds():
    with pytest.raises(ValidationError, match="positive"):
        RiskScoringConfig(
            direct_dependency_weight=0.0,
            transitive_dependency_weight=0.0,
            distance_weight=0.0,
            changed_function_weight=0.0,
            changed_class_weight=0.0,
            public_api_weight=0.0,
            cycle_weight=0.0,
        )
    with pytest.raises(ValidationError):
        RiskScoringConfig(direct_dependency_scale=0.0)
    with pytest.raises(ValidationError, match="increasing"):
        RiskScoringConfig(medium_threshold=50.0, high_threshold=40.0)


def test_code_change_risk_checks_consistent_impact_counts():
    summary = RiskSummary(risk_score=0.0, risk_level=RiskLevel.LOW)
    with pytest.raises(ValidationError, match="does not match"):
        CodeChangeRisk(
            changed_module="m",
            risk_summary=summary,
            direct_dependents=["a"],
            transitive_dependents=[],
            total_impacted_modules=0,
            maximum_impact_distance=1,
            changed_function_count=0,
            changed_class_count=0,
            public_api_changed=False,
            circular_dependency_involved=False,
        )
