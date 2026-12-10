
"""Tests for function-level code graph intelligence analysis."""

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


def test_detects_functions_without_incoming_calls():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.detect_entry_points() == [
        "app::helper",
        "app::main",
    ]


def test_detects_configured_entry_point_names():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        entry_point_names={"run"},
    )

    assert analyzer.detect_entry_points() == [
        "app::helper",
        "app::main",
        "app::run",
    ]


def test_custom_entry_point_names_replace_defaults():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        entry_point_names={"run"},
    )

    results = analyzer.detect_entry_points()

    assert "app::run" in results


def test_excludes_functions_by_node_id():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        excluded_functions={"app::main"},
    )

    assert analyzer.detect_entry_points() == [
        "app::helper",
    ]


def test_excludes_functions_by_qualified_name():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        excluded_functions={"helper"},
    )

    assert analyzer.detect_entry_points() == [
        "app::main",
    ]


def test_entry_point_is_not_duplicated_when_both_rules_match():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        entry_point_names={"main"},
    )

    results = analyzer.detect_entry_points()

    assert results.count("app::main") == 1


def test_entry_point_details_include_detection_reasons():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        entry_point_names={"run"},
    )

    details = analyzer.get_entry_point_details()

    details_by_id = {
        item["node_id"]: item
        for item in details
    }

    assert details_by_id["app::main"]["reasons"] == [
        "no_incoming_calls",
    ]

    assert details_by_id["app::run"]["reasons"] == [
        "configured_entry_point_name",
    ]

    assert details_by_id["app::helper"]["reasons"] == [
        "no_incoming_calls",
    ]


def test_entry_point_detection_is_deterministic():
    graph = create_graph()

    first = FunctionGraphAnalyzer(graph).detect_entry_points()
    second = FunctionGraphAnalyzer(graph).detect_entry_points()

    assert first == second


def test_duplicate_function_names_across_modules_are_supported():
    graph = FunctionCodeGraphInfo(
        nodes=[
            FunctionNode(
                qualified_name="main",
                module_name="auth",
                file_path="auth.py",
                line_number=1,
            ),
            FunctionNode(
                qualified_name="main",
                module_name="payment",
                file_path="payment.py",
                line_number=1,
            ),
        ],
        edges=[],
    )

    analyzer = FunctionGraphAnalyzer(graph)

    assert analyzer.detect_entry_points() == [
        "auth::main",
        "payment::main",
    ]


def test_configured_names_can_match_methods():
    graph = FunctionCodeGraphInfo(
        nodes=[
            FunctionNode(
                qualified_name="PaymentService.run",
                module_name="payment",
                file_path="payment.py",
                line_number=10,
            ),
        ],
        edges=[],
    )

    analyzer = FunctionGraphAnalyzer(
        graph,
        entry_point_names={"run"},
    )

    assert analyzer.detect_entry_points() == [
        "payment::PaymentService.run",
    ]


def test_rejects_string_as_entry_point_name_collection():
    with pytest.raises(TypeError, match="not a single string"):
        FunctionGraphAnalyzer(
            create_graph(),
            entry_point_names="main",
        )


def test_rejects_invalid_entry_point_names():
    with pytest.raises(ValueError, match="non-empty strings"):
        FunctionGraphAnalyzer(
            create_graph(),
            entry_point_names={"main", ""},
        )


def test_rejects_invalid_excluded_function_names():
    with pytest.raises(ValueError, match="non-empty strings"):
        FunctionGraphAnalyzer(
            create_graph(),
            excluded_functions={"main", ""},
        )


def test_rejects_non_graph_input():
    with pytest.raises(TypeError, match="FunctionCodeGraphInfo"):
        FunctionGraphAnalyzer(None)


def test_get_incoming_calls():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_incoming_calls("validate") == [
        "app::main",
    ]


def test_get_outgoing_calls():
    analyzer = FunctionGraphAnalyzer(create_graph())

    assert analyzer.get_outgoing_calls("main") == [
        "app::run",
        "app::validate",
    ]


def test_unknown_function_raises_error():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(ValueError, match="function does not exist"):
        analyzer.get_incoming_calls("missing")


def test_ambiguous_function_name_requires_node_id():
    graph = FunctionCodeGraphInfo(
        nodes=[
            FunctionNode(
                qualified_name="validate",
                module_name="auth",
                file_path="auth.py",
                line_number=1,
            ),
            FunctionNode(
                qualified_name="validate",
                module_name="payment",
                file_path="payment.py",
                line_number=1,
            ),
        ],
        edges=[],
    )

    analyzer = FunctionGraphAnalyzer(graph)

    with pytest.raises(ValueError, match="ambiguous function name"):
        analyzer.get_incoming_calls("validate")
