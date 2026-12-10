
"""Tests for function-level impact analysis."""

import pytest

from intelligence.code_graph.analyzer import FunctionGraphAnalyzer
from intelligence.code_graph.models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
)


def create_graph():
    """Create a graph with upstream and downstream dependencies."""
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
            qualified_name="notify",
            module_name="app",
            file_path="app.py",
            line_number=15,
        ),
        FunctionNode(
            qualified_name="log",
            module_name="app",
            file_path="app.py",
            line_number=20,
        ),
        FunctionNode(
            qualified_name="unused",
            module_name="app",
            file_path="app.py",
            line_number=25,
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
            caller="save",
            callee="notify",
            source_module="app",
        ),
        FunctionEdge(
            caller="notify",
            callee="log",
            source_module="app",
        ),
    ]

    return FunctionCodeGraphInfo(nodes=nodes, edges=edges)


def test_get_upstream_impact_returns_direct_and_indirect_callers():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_upstream_impact("save") == [
        "app::main",
        "app::validate",
    ]


def test_get_downstream_impact_returns_direct_and_indirect_callees():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_downstream_impact("save") == [
        "app::log",
        "app::notify",
    ]


def test_upstream_impact_excludes_selected_function():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert "app::save" not in analyzer.get_upstream_impact("save")


def test_downstream_impact_excludes_selected_function():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert "app::save" not in analyzer.get_downstream_impact("save")


def test_upstream_impact_for_root_function_is_empty():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_upstream_impact("main") == []


def test_downstream_impact_for_leaf_function_is_empty():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_downstream_impact("log") == []


def test_impact_analysis_supports_node_ids():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_upstream_impact("app::save") == [
        "app::main",
        "app::validate",
    ]


def test_impact_analysis_handles_cycles():
    graph = FunctionCodeGraphInfo(
        nodes=[
            FunctionNode(
                qualified_name="main",
                module_name="app",
                file_path="app.py",
                line_number=1,
            ),
            FunctionNode(
                qualified_name="first",
                module_name="app",
                file_path="app.py",
                line_number=5,
            ),
            FunctionNode(
                qualified_name="second",
                module_name="app",
                file_path="app.py",
                line_number=10,
            ),
            FunctionNode(
                qualified_name="unused",
                module_name="app",
                file_path="app.py",
                line_number=15,
            ),
        ],
        edges=[
            FunctionEdge(
                caller="main",
                callee="first",
                source_module="app",
            ),
            FunctionEdge(
                caller="first",
                callee="second",
                source_module="app",
            ),
            FunctionEdge(
                caller="second",
                callee="first",
                source_module="app",
            ),
        ],
    )

    analyzer = FunctionGraphAnalyzer(graph)

    assert analyzer.get_upstream_impact("first") == [
        "app::main",
        "app::second",
    ]

    assert analyzer.get_downstream_impact("first") == [
        "app::second",
    ]


def test_unknown_function_raises_error():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        ValueError,
        match="function does not exist",
    ):
        analyzer.get_upstream_impact("missing")


def test_impact_results_are_deterministic():
    analyzer = FunctionGraphAnalyzer(create_graph())

    first = analyzer.get_upstream_impact("save")
    second = analyzer.get_upstream_impact("save")

    assert first == second


def test_unrelated_functions_are_not_in_impact_results():
    analyzer = FunctionGraphAnalyzer(create_graph())

    upstream = analyzer.get_upstream_impact("save")
    downstream = analyzer.get_downstream_impact("save")

    assert "app::unused" not in upstream
    assert "app::unused" not in downstream
