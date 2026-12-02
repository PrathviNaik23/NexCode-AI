import pytest

from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine import analyze_module_impact
from intelligence.risk_engine import (
    CodeChange,
    RiskLevel,
    RiskScoringConfig,
)
from intelligence.risk_engine.scoring import (
    diminishing_score,
    risk_level_for_score,
    score_risk,
)


def test_diminishing_normalization_is_bounded_and_monotonic():
    assert diminishing_score(0, 5.0) == 0.0
    assert diminishing_score(5, 5.0) == 50.0
    assert diminishing_score(1000000, 5.0) < 100.0
    assert diminishing_score(100, 5.0) > diminishing_score(10, 5.0)
    with pytest.raises(ValueError):
        diminishing_score(-1, 5.0)


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (0.0, RiskLevel.LOW), (24.99, RiskLevel.LOW),
        (25.0, RiskLevel.MEDIUM), (49.99, RiskLevel.MEDIUM),
        (50.0, RiskLevel.HIGH), (74.99, RiskLevel.HIGH),
        (75.0, RiskLevel.CRITICAL), (100.0, RiskLevel.CRITICAL),
    ],
)
def test_risk_threshold_boundaries(score, level):
    assert risk_level_for_score(score) is level


def test_all_signals_combine_deterministically_and_stay_bounded():
    graph = DependencyGraph()
    graph.add_edge("client", "service")
    graph.add_edge("service", "core")
    graph.add_edge("other", "core")
    impact = analyze_module_impact(graph, "core")
    change = CodeChange(
        changed_module="core",
        changed_functions=["a", "b"],
        changed_classes=["C"],
        public_api_changed=True,
    )
    first = score_risk(change, impact, True)
    second = score_risk(change, impact, True)
    assert first.model_dump() == second.model_dump()
    assert 0 <= first.risk_score <= 100
    assert [factor.name for factor in first.factors] == sorted(
        factor.name for factor in first.factors
    )
    assert {factor.name for factor in first.factors} == {
        "changed_classes", "changed_functions", "circular_dependency",
        "direct_dependents", "maximum_impact_distance", "public_api_change",
        "transitive_dependents",
    }


def test_custom_configuration_changes_weight_and_thresholds():
    graph = DependencyGraph()
    graph.add_node("target")
    impact = analyze_module_impact(graph, "target")
    change = CodeChange(changed_module="target", public_api_changed=True)
    config = RiskScoringConfig(
        direct_dependency_weight=0.0,
        transitive_dependency_weight=0.0,
        distance_weight=0.0,
        changed_function_weight=0.0,
        changed_class_weight=0.0,
        public_api_weight=1.0,
        cycle_weight=0.0,
        medium_threshold=20.0,
        high_threshold=40.0,
        critical_threshold=60.0,
    )
    result = score_risk(change, impact, False, config)
    assert result.risk_score == 100.0
    assert result.risk_level is RiskLevel.CRITICAL
    assert next(factor for factor in result.factors if factor.name == "public_api_change").weight == 1.0
