"""Deterministic directed graph operations for internal module dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from collections import deque

from .models import (
    CircularDependency,
    DependencyEdge,
    DependencyGraphInfo,
    DependencyInfo,
    DependencyKind,
    DependencyNode,
)


class DependencyGraph:
    """Mutable in-memory graph with stable dependency and impact queries.

    Only resolved internal dependencies become graph edges. Nodes may be added
    explicitly to retain isolated modules.
    """

    def __init__(
        self,
        dependencies: Iterable[DependencyInfo] = (),
        *,
        module_file_paths: Mapping[str, str] | None = None,
    ) -> None:
        self._nodes: set[str] = set()
        self._adjacency: dict[str, set[str]] = {}
        self._reverse_adjacency: dict[str, set[str]] = {}
        self._module_file_paths: dict[str, str] = {}
        if module_file_paths is not None:
            for module_name, file_path in module_file_paths.items():
                self.add_module_file(module_name, file_path)
        for dependency in dependencies:
            self.add_dependency(dependency)

    def add_node(self, module_name: str) -> None:
        """Add a module node, including one with no dependencies."""
        self._validate_module_name(module_name)
        self._nodes.add(module_name)
        self._adjacency.setdefault(module_name, set())
        self._reverse_adjacency.setdefault(module_name, set())

    def add_edge(self, source_module: str, target_module: str) -> None:
        """Add a directed edge and create either endpoint if needed."""
        self._validate_module_name(source_module)
        self._validate_module_name(target_module)
        self.add_node(source_module)
        self.add_node(target_module)
        self._adjacency[source_module].add(target_module)
        self._reverse_adjacency[target_module].add(source_module)

    def add_dependency(self, dependency: DependencyInfo) -> None:
        """Add a source node and, for resolved internal imports, a graph edge."""
        if not isinstance(dependency, DependencyInfo):
            raise TypeError("dependency must be a DependencyInfo")
        self.add_node(dependency.source_module)
        if (
            dependency.kind is DependencyKind.INTERNAL
            and dependency.resolved_target_module is not None
        ):
            self.add_edge(dependency.source_module, dependency.resolved_target_module)
            if dependency.resolved_target_file is not None:
                self.add_module_file(dependency.resolved_target_module, dependency.resolved_target_file)

    def add_module_file(self, module_name: str, relative_file_path: str) -> None:
        """Associate repository-relative metadata with a module node."""
        self._validate_module_name(module_name)
        if not isinstance(relative_file_path, str) or not relative_file_path.strip():
            raise ValueError("relative_file_path must be a non-empty string")
        self.add_node(module_name)
        previous = self._module_file_paths.get(module_name)
        if previous is not None and previous != relative_file_path:
            raise ValueError(f"conflicting file paths for module {module_name!r}")
        self._module_file_paths[module_name] = relative_file_path

    @property
    def module_file_paths(self) -> dict[str, str]:
        """Return a copy of known module to repository-relative file metadata."""
        return dict(self._module_file_paths)

    def get_dependencies(self, module_name: str) -> list[str]:
        """Return direct dependencies of a module in sorted order."""
        self._validate_module_name(module_name)
        return sorted(self._adjacency.get(module_name, set()))

    def get_dependents(self, module_name: str) -> list[str]:
        """Return modules that directly depend on the requested module."""
        self._validate_module_name(module_name)
        return sorted(self._reverse_adjacency.get(module_name, set()))

    def dependency_counts(self) -> dict[str, int]:
        """Return the number of unique direct dependencies for each node."""
        return {name: len(self._adjacency[name]) for name in sorted(self._nodes)}

    def detect_cycles(self) -> list[CircularDependency]:
        """Return one deterministic closed cycle for each cyclic component."""
        components = self._strongly_connected_components()
        cycles: list[CircularDependency] = []
        for component in components:
            if len(component) == 1:
                only = next(iter(component))
                if only not in self._adjacency[only]:
                    continue
            cycle = self._find_cycle(component)
            if cycle:
                cycles.append(CircularDependency(modules=cycle))
        cycles.sort(key=lambda cycle: tuple(cycle.modules))
        return cycles

    def find_cycles(self) -> list[CircularDependency]:
        """Return canonical representative cycles (alias for ``detect_cycles``)."""
        return self.detect_cycles()

    @property
    def nodes(self) -> list[DependencyNode]:
        """Return graph nodes in deterministic module-name order."""
        return [DependencyNode(module_name=name) for name in sorted(self._nodes)]

    @property
    def edges(self) -> list[DependencyEdge]:
        """Return graph edges in deterministic source/target order."""
        return [
            DependencyEdge(source_module=source, target_module=target)
            for source in sorted(self._adjacency)
            for target in sorted(self._adjacency[source])
        ]

    @property
    def cycles(self) -> list[CircularDependency]:
        """Return deterministic representative cycles in the graph."""
        return self.find_cycles()

    @property
    def cyclic_modules(self) -> frozenset[str]:
        """Return every node that belongs to a cycle, including self-loops."""
        cyclic: set[str] = set()
        for component in self._strongly_connected_components():
            if len(component) > 1:
                cyclic.update(component)
            elif component:
                only = next(iter(component))
                if only in self._adjacency[only]:
                    cyclic.add(only)
        return frozenset(cyclic)

    def to_model(self) -> DependencyGraphInfo:
        """Create a stable Pydantic snapshot of this graph."""
        return DependencyGraphInfo(
            nodes=self.nodes,
            edges=self.edges,
            cycles=self.cycles,
        )

    def _strongly_connected_components(self) -> list[set[str]]:
        visited: set[str] = set()
        finish_order: list[str] = []
        components: list[set[str]] = []
        for node in sorted(self._nodes):
            if node in visited:
                continue
            visited.add(node)
            stack: list[tuple[str, Iterator[str]]] = [
                (node, iter(sorted(self._adjacency[node])))
            ]
            while stack:
                current, children_iterator = stack[-1]
                try:
                    child = next(children_iterator)
                except StopIteration:
                    stack.pop()
                    finish_order.append(current)
                    continue
                if child not in visited:
                    visited.add(child)
                    stack.append((child, iter(sorted(self._adjacency[child]))))

        visited.clear()
        for node in reversed(finish_order):
            if node in visited:
                continue
            component: set[str] = set()
            stack = [node]
            visited.add(node)
            while stack:
                current = stack.pop()
                component.add(current)
                for parent in sorted(self._reverse_adjacency[current], reverse=True):
                    if parent not in visited:
                        visited.add(parent)
                        stack.append(parent)
            components.append(component)
        return components

    def _find_cycle(self, component: set[str]) -> list[str] | None:
        """Find one lexicographically stable closed path in a cyclic component."""
        if not component:
            return None
        start = min(component)
        for first in sorted(self._adjacency[start] & component):
            if first == start:
                return [start, start]
            queue = deque([first])
            parents: dict[str, str | None] = {first: None}
            while queue:
                current = queue.popleft()
                for neighbor in sorted(self._adjacency[current] & component):
                    if neighbor == start:
                        path: list[str] = [current]
                        while True:
                            parent = parents[path[-1]]
                            if parent is None:
                                break
                            path.append(parent)
                        path.reverse()
                        return [start, *path, start]
                    if neighbor not in parents:
                        parents[neighbor] = current
                        queue.append(neighbor)
        return None

    @staticmethod
    def _validate_module_name(module_name: str) -> None:
        if not isinstance(module_name, str) or not module_name.strip():
            raise ValueError("module name must be a non-empty string")


def build_dependency_graph(
    dependencies: Iterable[DependencyInfo],
) -> DependencyGraphInfo:
    """Build and serialize a dependency graph from dependency records."""
    return DependencyGraph(dependencies).to_model()
