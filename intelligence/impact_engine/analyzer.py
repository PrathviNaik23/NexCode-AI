"""Static reverse dependency traversal for module and file impact queries."""

from __future__ import annotations

from collections import deque
from pathlib import PurePosixPath

from intelligence.dependency_engine.graph import DependencyGraph

from .models import ImpactAnalysis, ImpactKind, ImpactedModule


class ImpactAnalysisError(ValueError):
    """Raised when an impact target or dependency graph is invalid."""


def analyze_module_impact(graph: DependencyGraph, changed_module: str) -> ImpactAnalysis:
    """Find direct and transitive dependents using the graph's reverse index."""
    _validate_graph(graph)
    if not isinstance(changed_module, str) or not changed_module.strip():
        raise ImpactAnalysisError("changed_module must be a non-empty module name")
    if changed_module not in graph._nodes:
        raise ImpactAnalysisError(f"unknown module: {changed_module}")

    distances: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque([(changed_module, 0)])
    while queue:
        current, distance = queue.popleft()
        for dependent in graph._reverse_adjacency[current]:
            if dependent == changed_module or dependent in distances:
                continue
            next_distance = distance + 1
            distances[dependent] = next_distance
            queue.append((dependent, next_distance))

    direct = _items(graph, distances, ImpactKind.DIRECT, distance=1)
    transitive = _items(graph, distances, ImpactKind.TRANSITIVE, distance_greater_than=1)
    all_items = sorted((*direct, *transitive), key=lambda item: (item.distance, item.module_name))
    return ImpactAnalysis(
        changed_module=changed_module,
        direct_dependents=direct,
        transitive_dependents=transitive,
        all_impacted_modules=all_items,
    )


def analyze_file_impact(graph: DependencyGraph, changed_file: str) -> ImpactAnalysis:
    """Resolve an exact repository-relative path and analyze its module impact."""
    _validate_graph(graph)
    normalized = _validate_file_path(changed_file)
    path_to_module: dict[str, str] = {}
    for module_name, relative_path in graph.module_file_paths.items():
        candidate = _validate_file_path(relative_path)
        if candidate in path_to_module and path_to_module[candidate] != module_name:
            raise ImpactAnalysisError(f"ambiguous repository file mapping: {candidate}")
        path_to_module[candidate] = module_name
    module_name = path_to_module.get(normalized)
    if module_name is None:
        raise ImpactAnalysisError(f"unknown file: {normalized}")
    return analyze_module_impact(graph, module_name)


def _items(
    graph: DependencyGraph,
    distances: dict[str, int],
    kind: ImpactKind,
    *,
    distance: int | None = None,
    distance_greater_than: int | None = None,
) -> list[ImpactedModule]:
    selected = [
        name
        for name, value in distances.items()
        if (distance is None or value == distance)
        and (distance_greater_than is None or value > distance_greater_than)
    ]
    paths = graph._module_file_paths
    return [
        ImpactedModule(
            module_name=name,
            relative_file_path=paths.get(name),
            impact_kind=kind,
            distance=distances[name],
        )
        for name in sorted(selected, key=lambda item: (distances[item], item))
    ]


def _validate_graph(graph: DependencyGraph) -> None:
    if not isinstance(graph, DependencyGraph):
        raise ImpactAnalysisError("graph must be a DependencyGraph")
    nodes = graph._nodes
    forward = graph._adjacency
    reverse = graph._reverse_adjacency
    if not isinstance(nodes, set) or not isinstance(forward, dict) or not isinstance(reverse, dict):
        raise ImpactAnalysisError("dependency graph indexes are malformed")
    if set(forward) != nodes or set(reverse) != nodes:
        raise ImpactAnalysisError("dependency graph node indexes are inconsistent")
    for source, targets in forward.items():
        if not isinstance(source, str) or not source.strip() or not isinstance(targets, set):
            raise ImpactAnalysisError("dependency graph contains a malformed edge")
        for target in targets:
            if target not in nodes or not isinstance(reverse.get(target), set) or source not in reverse[target]:
                raise ImpactAnalysisError("dependency graph contains a malformed edge")
    for target, sources in reverse.items():
        if not isinstance(sources, set):
            raise ImpactAnalysisError("dependency graph contains a malformed reverse edge")
        for source in sources:
            if source not in nodes or target not in forward.get(source, set()):
                raise ImpactAnalysisError("dependency graph contains a malformed reverse edge")


def _validate_file_path(file_path: str) -> str:
    if not isinstance(file_path, str) or not file_path.strip():
        raise ImpactAnalysisError("changed_file must be a non-empty repository-relative path")
    if "\\" in file_path:
        raise ImpactAnalysisError("file path must use repository-relative POSIX separators")
    path = PurePosixPath(file_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in file_path.split("/")):
        raise ImpactAnalysisError("file path must be normalized and repository-relative")
    return path.as_posix()
