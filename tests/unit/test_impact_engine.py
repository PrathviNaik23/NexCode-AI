from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine.impact import analyze_module_impact


def test_reverse_dependency_integration_from_dependency_graph():
    graph = DependencyGraph()
    graph.add_edge("client", "service")
    graph.add_edge("service", "model")
    result = analyze_module_impact(graph, "model")
    assert [item.module_name for item in result.direct_dependents] == ["service"]
    assert [item.module_name for item in result.transitive_dependents] == ["client"]


def test_non_python_files_work_when_metadata_maps_them():
    graph = DependencyGraph(module_file_paths={"schema": "data/schema.json"})
    assert analyze_module_impact(graph, "schema").changed_module == "schema"
