
"""Tests for potential dead-code candidate detection."""

import pytest

from intelligence.code_graph.analyzer import FunctionGraphAnalyzer
from intelligence.code_graph.models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
)


def create_graph():
    nodes = [
        FunctionNode(
            qualified_name="main",
            module_name="app",
            file_path="app.py",
            line_number=1,
        ),
        FunctionNode(
            qualified_name="process",
            module_name="app",
            file_path="app.py",
            line_number=5,
        ),
        FunctionNode(
            qualified_name="validate",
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
        FunctionNode(
            qualified_name="helper",
            module_name="app",
            file_path="app.py",
            line_number=20,
        ),
        FunctionNode(
            qualified_name="orphan",
            module_name="app",
            file_path="app.py",
            line_number=25,
        ),
    ]

    edges = [
        FunctionEdge(
            caller="main",
            callee="process",
            source_module="app",
        ),
        FunctionEdge(
            caller="process",
            callee="validate",
            source_module="app",
        ),
        FunctionEdge(
            caller="unused",
            callee="helper",
            source_module="app",
        ),
    ]

    return FunctionCodeGraphInfo(nodes=nodes, edges=edges)


def test_detects_unreachable_functions_as_candidates():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["main"])

    candidate_names = {
        candidate["qualified_name"]
        for candidate in candidates
    }

    assert candidate_names == {
        "unused",
        "helper",
        "orphan",
    }


def test_reachable_functions_are_not_candidates():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["main"])

    candidate_names = {
        candidate["qualified_name"]
        for candidate in candidates
    }

    assert "main" not in candidate_names
    assert "process" not in candidate_names
    assert "validate" not in candidate_names


def test_candidate_contains_explanation_and_confidence():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["main"])

    by_name = {
        candidate["qualified_name"]: candidate
        for candidate in candidates
    }

    candidate = by_name["orphan"]

    assert candidate["node_id"] == "app::orphan"
    assert "not_reachable_from_entry_points" in candidate["reasons"]
    assert "no_incoming_calls" in candidate["reasons"]
    assert candidate["confidence"] == "medium"
    assert candidate["classification"] == "potential_dead_code"


def test_candidate_with_incoming_calls_has_lower_confidence():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["main"])

    by_name = {
        candidate["qualified_name"]: candidate
        for candidate in candidates
    }

    assert by_name["unused"]["confidence"] == "medium"
    assert by_name["helper"]["confidence"] == "low"

def test_candidate_results_are_deterministic():
    analyzer = FunctionGraphAnalyzer(create_graph())

    first = analyzer.get_dead_code_candidates(["main"])
    second = analyzer.get_dead_code_candidates(["main"])

    assert first == second


def test_candidates_support_node_id_entry_points():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["app::main"])

    candidate_names = {
        candidate["qualified_name"]
        for candidate in candidates
    }

    assert candidate_names == {
        "unused",
        "helper",
        "orphan",
    }


def test_multiple_entry_points_are_supported():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(
        ["main", "unused"]
    )

    candidate_names = {
        candidate["qualified_name"]
        for candidate in candidates
    }

    assert candidate_names == {"orphan"}


def test_excluded_functions_are_not_candidates():
    analyzer = FunctionGraphAnalyzer(
        create_graph(),
        excluded_functions=["unused"],
    )

    candidates = analyzer.get_dead_code_candidates(["main"])

    candidate_names = {
        candidate["qualified_name"]
        for candidate in candidates
    }

    assert "unused" not in candidate_names
    assert "helper" in candidate_names


def test_empty_entry_points_are_rejected():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        ValueError,
        match="at least one entry point",
    ):
        analyzer.get_dead_code_candidates([])


def test_unknown_entry_point_is_rejected():
    analyzer = FunctionGraphAnalyzer(create_graph())

    with pytest.raises(
        ValueError,
        match="function does not exist",
    ):
        analyzer.get_dead_code_candidates(["missing"])


def test_candidate_results_do_not_claim_proven_dead_code():
    analyzer = FunctionGraphAnalyzer(create_graph())

    candidates = analyzer.get_dead_code_candidates(["main"])

    assert all(
        candidate["classification"] == "potential_dead_code"
        for candidate in candidates
    )
