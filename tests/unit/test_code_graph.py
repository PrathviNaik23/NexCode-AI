
import pytest

from intelligence.ast_engine.models import (
    ClassInfo,
    CodeIntelligence,
    FunctionCallReference,
    FunctionInfo,
    ModuleInfo,
)
from intelligence.code_graph.builder import build_function_graph
from intelligence.code_graph.models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
)
from intelligence.code_graph.traversal import FunctionGraphTraversal


# ---------------------------------------------------------------------
# Builder test fixtures
# ---------------------------------------------------------------------

def create_intelligence():
    module = ModuleInfo(
        relative_file_path="app.py",
        module_name="app",
        functions=[
            FunctionInfo(name="main", line_number=1),
            FunctionInfo(name="validate", line_number=5),
            FunctionInfo(name="save", line_number=10),
        ],
        call_references=[
            FunctionCallReference(
                source_module="app",
                caller="main",
                target="validate",
                line_number=2,
                kind="name_call",
            ),
            FunctionCallReference(
                source_module="app",
                caller="main",
                target="save",
                line_number=3,
                kind="name_call",
            ),
            FunctionCallReference(
                source_module="app",
                caller="main",
                target="self.process",
                line_number=4,
                kind="attribute_call",
            ),
        ],
    )

    return CodeIntelligence(
        repository_path="/test",
        modules=[module],
        call_references=module.call_references,
    )


# ---------------------------------------------------------------------
# Traversal test fixtures
# ---------------------------------------------------------------------

def create_traversal_graph():
    nodes = [
        FunctionNode(
            qualified_name=name,
            module_name="app",
            file_path="app.py",
            line_number=index + 1,
        )
        for index, name in enumerate(
            ["main", "validate", "save", "notify", "unused"]
        )
    ]

    edges = [
        FunctionEdge(
            caller="main",
            callee="validate",
            source_module="app",
        ),
        FunctionEdge(
            caller="main",
            callee="save",
            source_module="app",
        ),
        FunctionEdge(
            caller="validate",
            callee="notify",
            source_module="app",
        ),
        FunctionEdge(
            caller="save",
            callee="notify",
            source_module="app",
        ),
    ]

    return FunctionCodeGraphInfo(nodes=nodes, edges=edges)


# ---------------------------------------------------------------------
# Function graph builder tests
# ---------------------------------------------------------------------

def test_builder_creates_function_nodes():
    graph = build_function_graph(create_intelligence())

    assert len(graph.nodes) == 3

    names = {node.qualified_name for node in graph.nodes}

    assert names == {"main", "validate", "save"}


def test_builder_resolves_unique_same_module_calls():
    graph = build_function_graph(create_intelligence())

    edges = {
        (edge.caller, edge.callee)
        for edge in graph.edges
    }

    assert edges == {
        ("main", "validate"),
        ("main", "save"),
    }


def test_builder_preserves_unresolved_attribute_calls():
    graph = build_function_graph(create_intelligence())

    assert len(graph.unresolved_calls) == 1

    unresolved = graph.unresolved_calls[0]

    assert unresolved.caller == "main"
    assert unresolved.target == "self.process"
    assert unresolved.kind == "attribute_call"


def test_builder_output_is_deterministic():
    intelligence = create_intelligence()

    first = build_function_graph(intelligence)
    second = build_function_graph(intelligence)

    assert first.model_dump() == second.model_dump()


def test_builder_preserves_isolated_functions():
    graph = build_function_graph(create_intelligence())

    isolated_candidates = {
        node.qualified_name
        for node in graph.nodes
        if node.qualified_name not in {
            edge.caller for edge in graph.edges
        }
        and node.qualified_name not in {
            edge.callee for edge in graph.edges
        }
    }

    assert isolated_candidates == set()


# ---------------------------------------------------------------------
# Function graph traversal tests
# ---------------------------------------------------------------------

def test_get_direct_callees():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_callees("main") == [
        "app::save",
        "app::validate",
    ]


def test_get_direct_callers():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_callers("notify") == [
        "app::save",
        "app::validate",
    ]


def test_get_all_callees():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_all_callees("main") == [
        "app::notify",
        "app::save",
        "app::validate",
    ]


def test_get_all_callers():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_all_callers("notify") == [
        "app::main",
        "app::save",
        "app::validate",
    ]


def test_find_shortest_path():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.find_path("main", "notify") == [
        "app::main",
        "app::save",
        "app::notify",
    ]


def test_find_path_returns_none_when_unreachable():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.find_path("main", "unused") is None


def test_get_isolated_functions():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_isolated_functions() == ["app::unused"]


def test_get_reachable_functions():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    assert traversal.get_reachable_functions(["main"]) == [
        "app::main",
        "app::notify",
        "app::save",
        "app::validate",
    ]


def test_unknown_function_raises_error():
    traversal = FunctionGraphTraversal(create_traversal_graph())

    with pytest.raises(ValueError, match="function does not exist"):
        traversal.get_callees("missing")


def test_traversal_handles_cycles():
    graph = create_traversal_graph()

    graph.edges.append(
        FunctionEdge(
            caller="notify",
            callee="main",
            source_module="app",
        )
    )

    traversal = FunctionGraphTraversal(graph)

    assert traversal.get_all_callees("main") == [
        "app::notify",
        "app::save",
        "app::validate",
    ]


# ---------------------------------------------------------------------
# Function identity and builder regression tests
# ---------------------------------------------------------------------

def test_duplicate_function_names_in_different_modules_have_unique_ids():
    intelligence = CodeIntelligence(
        repository_path="/test",
        modules=[
            ModuleInfo(
                relative_file_path="auth.py",
                module_name="auth",
                functions=[
                    FunctionInfo(name="validate", line_number=1),
                ],
            ),
            ModuleInfo(
                relative_file_path="payment.py",
                module_name="payment",
                functions=[
                    FunctionInfo(name="validate", line_number=1),
                ],
            ),
        ],
    )

    graph = build_function_graph(intelligence)

    node_ids = {node.node_id for node in graph.nodes}

    assert node_ids == {
        "auth::validate",
        "payment::validate",
    }


def test_edges_use_module_qualified_endpoint_ids():
    intelligence = CodeIntelligence(
        repository_path="/test",
        modules=[
            ModuleInfo(
                relative_file_path="auth.py",
                module_name="auth",
                functions=[
                    FunctionInfo(name="main", line_number=1),
                    FunctionInfo(name="validate", line_number=5),
                ],
                call_references=[
                    FunctionCallReference(
                        source_module="auth",
                        caller="main",
                        target="validate",
                        line_number=2,
                        kind="name_call",
                    ),
                ],
            ),
        ],
    )

    graph = build_function_graph(intelligence)

    assert len(graph.edges) == 1

    edge = graph.edges[0]

    assert edge.caller_id == "auth::main"
    assert edge.callee_id == "auth::validate"


def test_bare_name_call_does_not_resolve_to_class_method():
    intelligence = CodeIntelligence(
        repository_path="/test",
        modules=[
            ModuleInfo(
                relative_file_path="app.py",
                module_name="app",
                functions=[
                    FunctionInfo(name="main", line_number=1),
                ],
                classes=[
                    ClassInfo(
                        name="Validator",
                        line_number=5,
                        methods=[
                            FunctionInfo(
                                name="validate",
                                line_number=6,
                            ),
                        ],
                    ),
                ],
                call_references=[
                    FunctionCallReference(
                        source_module="app",
                        caller="main",
                        target="validate",
                        line_number=2,
                        kind="name_call",
                    ),
                ],
            ),
        ],
    )

    graph = build_function_graph(intelligence)

    assert graph.edges == []
    assert len(graph.unresolved_calls) == 1
    assert graph.unresolved_calls[0].target == "validate"


def test_module_references_are_merged_with_repository_references():
    module = ModuleInfo(
        relative_file_path="app.py",
        module_name="app",
        functions=[
            FunctionInfo(name="main", line_number=1),
            FunctionInfo(name="validate", line_number=5),
            FunctionInfo(name="save", line_number=10),
        ],
        call_references=[
            FunctionCallReference(
                source_module="app",
                caller="main",
                target="validate",
                line_number=2,
                kind="name_call",
            ),
            FunctionCallReference(
                source_module="app",
                caller="main",
                target="save",
                line_number=3,
                kind="name_call",
            ),
        ],
    )

    intelligence = CodeIntelligence(
        repository_path="/test",
        modules=[module],
        call_references=[
            module.call_references[0],
        ],
    )

    graph = build_function_graph(intelligence)

    assert {
        (edge.caller_id, edge.callee_id)
        for edge in graph.edges
    } == {
        ("app::main", "app::validate"),
        ("app::main", "app::save"),
    }


def test_duplicate_function_identity_is_rejected():
    intelligence = CodeIntelligence(
        repository_path="/test",
        modules=[
            ModuleInfo(
                relative_file_path="app.py",
                module_name="app",
                functions=[
                    FunctionInfo(name="validate", line_number=1),
                    FunctionInfo(name="validate", line_number=5),
                ],
            ),
        ],
    )

    with pytest.raises(ValueError, match="duplicate function identity"):
        build_function_graph(intelligence)


# ---------------------------------------------------------------------
# Globally unique traversal identity regression tests
# ---------------------------------------------------------------------

def test_traversal_resolves_duplicate_names_using_node_ids():
    nodes = [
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
        FunctionNode(
            qualified_name="main",
            module_name="auth",
            file_path="auth.py",
            line_number=5,
        ),
    ]

    edges = [
        FunctionEdge(
            caller="main",
            callee="validate",
            source_module="auth",
            callee_module="auth",
        ),
    ]

    traversal = FunctionGraphTraversal(
        FunctionCodeGraphInfo(nodes=nodes, edges=edges)
    )

    assert traversal.get_callees("auth::main") == [
        "auth::validate",
    ]

    assert traversal.get_callees("payment::validate") == []


def test_ambiguous_function_name_requires_node_id():
    nodes = [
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
    ]

    traversal = FunctionGraphTraversal(
        FunctionCodeGraphInfo(nodes=nodes, edges=[])
    )

    with pytest.raises(ValueError, match="ambiguous function name"):
        traversal.get_callees("validate")



def test_traversal_rejects_unknown_edge_endpoint():
    from pydantic import ValidationError

    nodes = [
        FunctionNode(
            qualified_name="main",
            module_name="app",
            file_path="app.py",
            line_number=1,
        ),
    ]

    edges = [
        FunctionEdge(
            caller="main",
            callee="missing",
            source_module="app",
        ),
    ]

    with pytest.raises(
        ValidationError,
        match="edge references unknown callee node",
    ):
        FunctionCodeGraphInfo(nodes=nodes, edges=edges)
