import pytest

from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.risk_engine import (
    CodeChange,
    RiskAnalysisError,
    RiskLevel,
    RiskScoringConfig,
    analyze_file_risk,
    analyze_module_risk,
)


def test_zero_risk_no_impact_and_empty_graph_node():
    graph = DependencyGraph()
    graph.add_node("isolated")
    result = analyze_module_risk(graph, CodeChange(changed_module="isolated"))
    assert result.risk_summary.risk_score == 0.0
    assert result.risk_summary.risk_level is RiskLevel.LOW
    assert result.direct_dependents == []
    assert result.transitive_dependents == []
    assert result.total_impacted_modules == 0


def test_direct_transitive_change_and_cycle_signals_flow_to_result():
    graph = DependencyGraph()
    graph.add_edge("client", "service")
    graph.add_edge("service", "core")
    graph.add_edge("core", "cycle_peer")
    graph.add_edge("cycle_peer", "core")
    change = CodeChange(
        changed_module="core",
        changed_file="src/core.py",
        changed_functions=["run"],
        changed_classes=["Engine"],
        public_api_changed=True,
    )
    result = analyze_module_risk(graph, change)
    assert result.direct_dependents == ["cycle_peer", "service"]
    assert result.transitive_dependents == ["client"]
    assert result.total_impacted_modules == 3
    assert result.maximum_impact_distance == 2
    assert result.changed_function_count == result.changed_class_count == 1
    assert result.public_api_changed and result.circular_dependency_involved
    assert result.risk_summary.risk_score > 0


def test_file_risk_uses_graph_mapping_and_reports_file():
    graph = DependencyGraph(module_file_paths={"lib": "lib/index.ts", "app": "app.ts"})
    graph.add_edge("app", "lib")
    change = CodeChange(changed_module="lib", changed_file="lib/index.ts")
    result = analyze_file_risk(graph, change)
    assert result.changed_module == "lib"
    assert result.changed_file == "lib/index.ts"
    assert result.direct_dependents == ["app"]


def test_large_dependency_count_uses_bounded_normalization():
    graph = DependencyGraph()
    graph.add_node("target")
    for index in range(2000):
        graph.add_edge(f"dependent{index:04d}", "target")
    result = analyze_module_risk(graph, CodeChange(changed_module="target"))
    assert result.total_impacted_modules == 2000
    assert 0 <= result.risk_summary.risk_score <= 100
    direct = next(factor for factor in result.risk_summary.factors if factor.name == "direct_dependents")
    assert direct.score < 100


def test_repeated_analysis_and_impacted_module_order_are_deterministic():
    graph = DependencyGraph()
    graph.add_edge("z", "target")
    graph.add_edge("a", "target")
    change = CodeChange(changed_module="target")
    first = analyze_module_risk(graph, change)
    second = analyze_module_risk(graph, change)
    assert first.model_dump() == second.model_dump()
    assert first.direct_dependents == ["a", "z"]


def test_unknown_file_invalid_config_and_missing_graph_metadata_raise():
    graph = DependencyGraph(module_file_paths={"m": "src/m.py"})
    with pytest.raises(RiskAnalysisError, match="unknown file"):
        analyze_file_risk(
            graph, CodeChange(changed_module="m", changed_file="missing.py")
        )
    with pytest.raises(RiskAnalysisError, match="config"):
        analyze_module_risk(graph, CodeChange(changed_module="m"), object())
    with pytest.raises(RiskAnalysisError, match="unknown file"):
        analyze_file_risk(
            DependencyGraph(), CodeChange(changed_module="m", changed_file="m.py")
        )


def test_custom_config_is_used_for_aggregate_and_thresholds():
    graph = DependencyGraph()
    graph.add_node("m")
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
    result = analyze_module_risk(
        graph, CodeChange(changed_module="m", public_api_changed=True), config
    )
    assert result.risk_summary.risk_level is RiskLevel.CRITICAL
    assert result.risk_summary.risk_score == 100.0
