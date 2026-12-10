
"""Tests for function call graph metrics."""

import pytest

from intelligence.code_graph.analyzer import FunctionGraphAnalyzer
from intelligence.code_graph.models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
)


def create_graph():
    """Create a graph containing connected and isolated functions."""
    nodes = [
        FunctionNode(
            qualified_name="main",
            module_name="app",
            file_path="app.py",
            line_number=1,
        ),
        FunctionNode(
            qualified_name="validate",
            module_name="app",
            file_path="app.py",
            line_number=5,
        ),
        FunctionNode(
            qualified_name="save",
            module_name="app",
            file_path="app.py",
            line_number=10,
        ),
        FunctionNode(
            qualified_name="run",
            module_name="app",
            file_path="app.py",
            line_number=15,
        ),
        FunctionNode(
            qualified_name="helper",
            module_name="app",
            file_path="app.py",
            line_number=20,
        ),
    ]

    edges = [
        FunctionEdge(
            caller="main",
            callee="validate",
            source_module="app",
        ),
        FunctionEdge(
            caller="validate",
            callee="save",
            source_module="app",
        ),
        FunctionEdge(
            caller="main",
            callee="run",
            source_module="app",
        ),
    ]

    return FunctionCodeGraphInfo(nodes=nodes, edges=edges)


def test_graph_metrics_return_correct_node_and_edge_counts():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["node_count"] == 5
    assert metrics["edge_count"] == 3


def test_graph_metrics_count_isolated_functions():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["isolated_function_count"] == 1


def test_graph_metrics_count_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["entry_point_count"] == 2


def test_graph_metrics_calculate_maximum_degrees():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["max_in_degree"] == 1
    assert metrics["max_out_degree"] == 2


def test_graph_metrics_calculate_average_degrees():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["average_in_degree"] == pytest.approx(0.6)
    assert metrics["average_out_degree"] == pytest.approx(0.6)


def test_reachability_metrics_are_none_without_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics()

    assert metrics["reachable_function_count"] is None
    assert metrics["unreachable_function_count"] is None


def test_graph_metrics_calculate_reachability():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics(
        entry_points=["main"],
    )

    assert metrics["reachable_function_count"] == 4
    assert metrics["unreachable_function_count"] == 1


def test_graph_metrics_support_multiple_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics(
        entry_points=["main", "helper"],
    )

    assert metrics["reachable_function_count"] == 5
    assert metrics["unreachable_function_count"] == 0


def test_graph_metrics_support_node_id_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    metrics = analyzer.get_graph_metrics(
        entry_points=["app::main"],
    )

    assert metrics["reachable_function_count"] == 4
    assert metrics["unreachable_function_count"] == 1


def test_graph_metrics_reject_empty_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(ValueError, match="at least one entry point"):
        analyzer.get_graph_metrics(entry_points=[])


def test_graph_metrics_reject_string_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(TypeError, match="not a single string"):
        analyzer.get_graph_metrics(entry_points="main")


def test_graph_metrics_reject_unknown_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(ValueError, match="function does not exist"):
        analyzer.get_graph_metrics(entry_points=["missing"])


def test_empty_graph_metrics():
    graph = FunctionCodeGraphInfo(
        nodes=[],
        edges=[],
    )

    analyzer = FunctionGraphAnalyzer(graph)

    metrics = analyzer.get_graph_metrics()

    assert metrics["node_count"] == 0
    assert metrics["edge_count"] == 0
    assert metrics["isolated_function_count"] == 0
    assert metrics["entry_point_count"] == 0
    assert metrics["max_in_degree"] == 0
    assert metrics["max_out_degree"] == 0
    assert metrics["average_in_degree"] == 0.0
    assert metrics["average_out_degree"] == 0.0
    assert metrics["reachable_function_count"] is None
    assert metrics["unreachable_function_count"] is None


def test_all_isolated_functions_are_counted():
    graph = FunctionCodeGraphInfo(
        nodes=[
            FunctionNode(
                qualified_name="first",
                module_name="app",
                file_path="app.py",
                line_number=1,
            ),
            FunctionNode(
                qualified_name="second",
                module_name="app",
                file_path="app.py",
                line_number=5,
            ),
        ],
        edges=[],
    )

    analyzer = FunctionGraphAnalyzer(graph)

    metrics = analyzer.get_graph_metrics()

    assert metrics["node_count"] == 2
    assert metrics["edge_count"] == 0
    assert metrics["isolated_function_count"] == 2
    assert metrics["max_in_degree"] == 0
    assert metrics["max_out_degree"] == 0


def test_graph_metrics_are_deterministic():
    graph = create_graph()

    first = FunctionGraphAnalyzer(graph).get_graph_metrics()
    second = FunctionGraphAnalyzer(graph).get_graph_metrics()

    assert first == second
