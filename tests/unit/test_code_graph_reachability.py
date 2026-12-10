
"""Tests for function reachability analysis."""

import pytest

from intelligence.code_graph.analyzer import FunctionGraphAnalyzer
from intelligence.code_graph.models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
)


def create_graph():
    """Create a graph with reachable and unreachable functions."""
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
            qualified_name="unused",
            module_name="app",
            file_path="app.py",
            line_number=20,
        ),
        FunctionNode(
            qualified_name="helper",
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
            caller="main",
            callee="notify",
            source_module="app",
        ),
    ]

    return FunctionCodeGraphInfo(nodes=nodes, edges=edges)


def test_detects_unreachable_functions():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_unreachable_functions(["main"]) == [
        "app::helper",
        "app::unused",
    ]


def test_returns_no_unreachable_functions_when_all_are_reachable():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_unreachable_functions(
        ["main", "unused", "helper"]
    ) == []


def test_supports_multiple_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_unreachable_functions(
        ["main", "unused"]
    ) == ["app::helper"]


def test_entry_point_itself_is_reachable():
    analyzer = FunctionGraphAnalyzer(create_graph())

    unreachable = analyzer.get_unreachable_functions(["unused"])

    assert "app::unused" not in unreachable
    assert "app::main" in unreachable


def test_supports_node_id_as_entry_point():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_unreachable_functions(
        ["app::main"]
    ) == [
        "app::helper",
        "app::unused",
    ]


def test_reachability_handles_cycles():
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

    assert analyzer.get_unreachable_functions(["main"]) == [
        "app::unused",
    ]


def test_unknown_entry_point_raises_error():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        ValueError,
        match="function does not exist",
    ):
        analyzer.get_unreachable_functions(["missing"])


def test_rejects_empty_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        ValueError,
        match="at least one entry point",
    ):
        analyzer.get_unreachable_functions([])


def test_rejects_string_instead_of_entry_point_collection():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        TypeError,
        match="iterable of function names",
    ):
        analyzer.get_unreachable_functions("main")


def test_reachability_result_is_deterministic():
    analyzer = FunctionGraphAnalyzer(create_graph())

    first = analyzer.get_unreachable_functions(["main"])
    second = analyzer.get_unreachable_functions(["main"])

    assert first == second
