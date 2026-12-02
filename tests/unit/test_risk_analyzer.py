import pytest

from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.risk_engine import CodeChange, RiskAnalysisError
from intelligence.risk_engine.analyzer import collect_risk_signals


def test_collects_direct_transitive_and_maximum_distance_signals():
    graph = DependencyGraph()
    graph.add_edge("app", "service")
    graph.add_edge("service", "core")
    graph.add_edge("job", "core")
    signals = collect_risk_signals(graph, CodeChange(changed_module="core"))
    assert signals.impact.direct_count == 2
    assert signals.impact.transitive_count == 1
    assert signals.impact.maximum_impact_depth == 2


def test_cycle_membership_includes_nodes_not_in_representative_cycle():
    graph = DependencyGraph()
    for source, target in [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("D", "A")]:
        graph.add_edge(source, target)
    assert "D" not in {name for cycle in graph.cycles for name in cycle.modules[:-1]}
    assert "D" in graph.cyclic_modules
    signals = collect_risk_signals(graph, CodeChange(changed_module="D"))
    assert signals.circular_dependency_involved is True


def test_unknown_module_invalid_change_and_non_graph_raise_domain_error():
    graph = DependencyGraph()
    with pytest.raises(RiskAnalysisError, match="unknown module"):
        collect_risk_signals(graph, CodeChange(changed_module="missing"))
    with pytest.raises(RiskAnalysisError, match="CodeChange"):
        collect_risk_signals(graph, object())
    with pytest.raises(RiskAnalysisError, match="DependencyGraph"):
        collect_risk_signals(object(), CodeChange(changed_module="m"))


def test_file_analysis_requires_mapped_metadata_and_consistent_target():
    graph = DependencyGraph(module_file_paths={"module": "src/module.js"})
    with pytest.raises(RiskAnalysisError, match="unknown file"):
        collect_risk_signals(
            graph, CodeChange(changed_module="module", changed_file="src/unknown.js"), by_file=True
        )
    with pytest.raises(RiskAnalysisError, match="different module"):
        collect_risk_signals(
            graph, CodeChange(changed_module="other", changed_file="src/module.js"), by_file=True
        )


def test_file_analysis_without_file_is_rejected():
    with pytest.raises(RiskAnalysisError, match="requires changed_file"):
        collect_risk_signals(
            DependencyGraph(), CodeChange(changed_module="m"), by_file=True
        )
