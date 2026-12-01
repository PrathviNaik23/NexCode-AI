from intelligence.dependency_engine.graph import DependencyGraph, build_dependency_graph
from intelligence.dependency_engine.models import DependencyInfo, DependencyKind


def dependency(source: str, target: str, kind: DependencyKind = DependencyKind.INTERNAL):
    return DependencyInfo(
        source_module=source,
        imported_module=target,
        kind=kind,
        line_number=1,
        resolved_target_module=target if kind is DependencyKind.INTERNAL else None,
    )


def test_add_nodes_and_edges_are_reflected_in_graph_model() -> None:
    graph = DependencyGraph()
    graph.add_node("isolated")
    graph.add_edge("app.main", "app.services.user")

    snapshot = graph.to_model()

    assert [node.module_name for node in snapshot.nodes] == [
        "app.main",
        "app.services.user",
        "isolated",
    ]
    assert [(edge.source_module, edge.target_module) for edge in snapshot.edges] == [
        ("app.main", "app.services.user")
    ]


def test_dependencies_and_reverse_dependents() -> None:
    graph = DependencyGraph()
    graph.add_edge("api.users", "services.user")
    graph.add_edge("services.user", "models.user")
    graph.add_edge("jobs.cleanup", "models.user")

    assert graph.get_dependencies("api.users") == ["services.user"]
    assert graph.get_dependents("models.user") == ["jobs.cleanup", "services.user"]
    assert graph.get_dependents("unknown") == []


def test_dependency_counts_count_unique_outgoing_edges() -> None:
    graph = DependencyGraph()
    graph.add_edge("app.main", "services.user")
    graph.add_edge("app.main", "services.user")
    graph.add_edge("app.main", "models.user")
    graph.add_node("isolated")

    assert graph.dependency_counts() == {
        "app.main": 2,
        "isolated": 0,
        "models.user": 0,
        "services.user": 0,
    }


def test_dependency_records_build_internal_edges_only() -> None:
    graph = DependencyGraph(
        [
            dependency("app.main", "app.service"),
            dependency("app.main", "os", DependencyKind.STDLIB),
            dependency("app.main", "requests", DependencyKind.EXTERNAL),
        ]
    )

    assert graph.get_dependencies("app.main") == ["app.service"]
    assert graph.get_dependencies("os") == []
    assert graph.get_dependencies("requests") == []


def test_simple_cycle_is_reported_as_closed_path() -> None:
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")

    cycles = graph.detect_cycles()

    assert len(cycles) == 1
    assert cycles[0].modules == ["A", "B", "C", "A"]


def test_multiple_disjoint_cycles_are_reported_deterministically() -> None:
    graph = DependencyGraph()
    graph.add_edge("zeta", "eta")
    graph.add_edge("eta", "zeta")
    graph.add_edge("beta", "alpha")
    graph.add_edge("alpha", "beta")

    cycles = graph.detect_cycles()

    assert [cycle.modules for cycle in cycles] == [
        ["alpha", "beta", "alpha"],
        ["eta", "zeta", "eta"],
    ]


def test_two_node_cycle_is_canonicalized() -> None:
    graph = DependencyGraph()
    graph.add_edge("B", "A")
    graph.add_edge("A", "B")

    assert [cycle.modules for cycle in graph.find_cycles()] == [["A", "B", "A"]]


def test_self_dependency_is_reported_as_cycle() -> None:
    graph = DependencyGraph()
    graph.add_edge("module", "module")

    assert [cycle.modules for cycle in graph.find_cycles()] == [["module", "module"]]


def test_overlapping_cycles_in_one_component_report_canonical_representative() -> None:
    graph = DependencyGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "A")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")

    cycles = graph.find_cycles()

    assert len(cycles) == 1
    assert cycles[0].modules[0] == "A"
    assert cycles[0].modules[-1] == "A"


def test_large_cycle_and_reverse_lookup_do_not_depend_on_python_recursion(
) -> None:
    graph = DependencyGraph()
    size = 1500
    for index in range(size - 1):
        graph.add_edge(f"module_{index:04d}", f"module_{index + 1:04d}")
    graph.add_edge(f"module_{size - 1:04d}", "module_0000")

    cycle = graph.find_cycles()[0]

    assert len(cycle.modules) == size + 1
    assert cycle.modules[0] == "module_0000"
    assert graph.get_dependents("module_0000") == [f"module_{size - 1:04d}"]


def test_public_graph_properties_match_serialized_snapshot() -> None:
    graph = DependencyGraph()
    graph.add_edge("a", "b")

    snapshot = graph.to_model()

    assert graph.nodes == snapshot.nodes
    assert graph.edges == snapshot.edges
    assert graph.cycles == snapshot.cycles


def test_acyclic_graph_has_no_cycles() -> None:
    graph = DependencyGraph()
    graph.add_edge("api.users", "services.user")
    graph.add_edge("services.user", "models.user")

    assert graph.detect_cycles() == []


def test_deterministic_nodes_edges_and_cycles() -> None:
    first = DependencyGraph()
    first.add_edge("z", "y")
    first.add_edge("a", "b")
    second = DependencyGraph()
    second.add_edge("a", "b")
    second.add_edge("z", "y")

    assert first.to_model().model_dump() == second.to_model().model_dump()


def test_graph_can_be_built_from_dependency_records() -> None:
    snapshot = build_dependency_graph(
        [dependency("app.main", "app.service"), dependency("app.service", "app.model")]
    )

    assert [(edge.source_module, edge.target_module) for edge in snapshot.edges] == [
        ("app.main", "app.service"),
        ("app.service", "app.model"),
    ]


def test_invalid_nodes_and_dependency_records_raise_clear_errors() -> None:
    graph = DependencyGraph()

    try:
        graph.add_node("")
    except ValueError as error:
        assert "non-empty" in str(error)
    else:
        raise AssertionError("empty module name should fail")

    try:
        graph.add_dependency("not a dependency")  # type: ignore[arg-type]
    except TypeError as error:
        assert "DependencyInfo" in str(error)
    else:
        raise AssertionError("invalid dependency should fail")
