import pytest

from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine import (
    ImpactAnalysisError,
    ImpactKind,
    analyze_file_impact,
    analyze_module_impact,
)


def names(items):
    return [item.module_name for item in items]


def test_empty_and_isolated_graph_have_no_impact():
    graph = DependencyGraph()
    with pytest.raises(ImpactAnalysisError, match="unknown module"):
        analyze_module_impact(graph, "lonely")
    graph.add_node("lonely")
    result = analyze_module_impact(graph, "lonely")
    assert result.all_impacted_modules == []
    assert result.maximum_impact_depth == 0


def test_direct_and_transitive_reverse_relationships():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")
    result = analyze_module_impact(graph, "D")
    assert names(result.direct_dependents) == ["C"]
    assert names(result.transitive_dependents) == ["B", "A"]
    assert [item.distance for item in result.all_impacted_modules] == [1, 2, 3]
    assert [item.impact_kind for item in result.direct_dependents] == [ImpactKind.DIRECT]


def test_multiple_direct_dependents_and_diamond_are_unique():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "D")
    graph.add_edge("C", "D")
    result = analyze_module_impact(graph, "D")
    assert names(result.direct_dependents) == ["B", "C"]
    assert names(result.transitive_dependents) == ["A"]
    assert names(result.all_impacted_modules) == ["B", "C", "A"]


def test_shortest_path_wins_when_node_has_multiple_paths():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "D")
    graph.add_edge("A", "C")
    graph.add_edge("C", "E")
    graph.add_edge("E", "D")
    result = analyze_module_impact(graph, "D")
    assert {item.module_name: item.distance for item in result.all_impacted_modules} == {
        "B": 1, "E": 1, "A": 2, "C": 2
    }


def test_cycle_terminates_and_excludes_changed_module_including_self_loop():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")
    graph.add_edge("A", "A")
    result = analyze_module_impact(graph, "A")
    assert names(result.all_impacted_modules) == ["C", "B"]
    assert "A" not in names(result.all_impacted_modules)


def test_deterministic_sort_order_and_summary_properties():
    graph = DependencyGraph()
    for source, target in [("z", "changed"), ("a", "changed"), ("b", "a")]:
        graph.add_edge(source, target)
    first = analyze_module_impact(graph, "changed")
    second = analyze_module_impact(graph, "changed")
    assert first.model_dump() == second.model_dump()
    assert names(first.all_impacted_modules) == ["a", "z", "b"]
    assert (first.direct_count, first.transitive_count, first.total_count) == (2, 1, 3)
    assert first.maximum_impact_depth == 2


def test_file_impact_uses_exact_registered_repository_path():
    graph = DependencyGraph(module_file_paths={"changed": "src/pkg/mod.py", "user": "src/user.py"})
    graph.add_edge("user", "changed")
    result = analyze_file_impact(graph, "src/pkg/mod.py")
    assert names(result.direct_dependents) == ["user"]
    assert result.direct_dependents[0].relative_file_path == "src/user.py"
    with pytest.raises(ImpactAnalysisError, match="unknown file"):
        analyze_file_impact(graph, "src/pkg/other.py")


@pytest.mark.parametrize("path", ["", "/root/a.py", "../a.py", "a/../b.py", "a\\b.py"])
def test_invalid_file_paths_are_rejected(path):
    with pytest.raises(ImpactAnalysisError, match="path"):
        analyze_file_impact(DependencyGraph(), path)


def test_invalid_target_and_graph_type_are_clear_errors():
    with pytest.raises(ImpactAnalysisError, match="non-empty"):
        analyze_module_impact(DependencyGraph(), " ")
    with pytest.raises(ImpactAnalysisError, match="DependencyGraph"):
        analyze_module_impact(object(), "a")


def test_duplicate_edges_and_repeated_paths_do_not_mutate_graph():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("A", "B")
    graph.add_edge("B", "D")
    graph.add_edge("A", "C")
    graph.add_edge("C", "D")
    before = graph.to_model().model_dump()
    result = analyze_module_impact(graph, "D")
    assert names(result.all_impacted_modules) == ["B", "C", "A"]
    assert graph.to_model().model_dump() == before


def test_large_linear_graph_uses_iterative_traversal():
    graph = DependencyGraph()
    for index in range(1500):
        graph.add_edge(f"m{index}", f"m{index + 1}")
    result = analyze_module_impact(graph, "m1500")
    assert result.total_count == 1500
    assert result.maximum_impact_depth == 1500


def test_malformed_graph_indexes_are_rejected():
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph._reverse_adjacency["B"].clear()
    with pytest.raises(ImpactAnalysisError, match="malformed edge"):
        analyze_module_impact(graph, "B")
