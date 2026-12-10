
"""Iterative traversal and query operations for function call graphs."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable

from .models import FunctionCodeGraphInfo


class FunctionGraphTraversal:
    """Provide deterministic queries over a function-level call graph."""

    def __init__(self, graph: FunctionCodeGraphInfo) -> None:
        if not isinstance(graph, FunctionCodeGraphInfo):
            raise TypeError("graph must be a FunctionCodeGraphInfo instance")

        self._graph = graph

        # Globally unique node IDs are the only internal graph identities.
        self._nodes: dict[str, object] = {}
        self._name_index: dict[str, list[str]] = defaultdict(list)

        for node in graph.nodes:
            node_id = node.node_id

            if node_id in self._nodes:
                raise ValueError(
                    f"duplicate function node ID: {node_id!r}"
                )

            self._nodes[node_id] = node
            self._name_index[node.qualified_name].append(node_id)

        self._adjacency: dict[str, set[str]] = {
            node_id: set() for node_id in self._nodes
        }
        self._reverse_adjacency: dict[str, set[str]] = {
            node_id: set() for node_id in self._nodes
        }

        for edge in graph.edges:
            caller_id = edge.caller_id
            callee_id = edge.callee_id

            if caller_id not in self._nodes:
                raise ValueError(
                    f"unknown caller node: {caller_id!r}"
                )

            if callee_id not in self._nodes:
                raise ValueError(
                    f"unknown callee node: {callee_id!r}"
                )

            self._adjacency[caller_id].add(callee_id)
            self._reverse_adjacency[callee_id].add(caller_id)

        # Make alias lookup deterministic.
        for node_ids in self._name_index.values():
            node_ids.sort()

    def get_callees(self, function_name: str) -> list[str]:
        """Return direct callees as globally unique node IDs."""
        node_id = self._resolve_function(function_name)
        return sorted(self._adjacency[node_id])

    def get_callers(self, function_name: str) -> list[str]:
        """Return direct callers as globally unique node IDs."""
        node_id = self._resolve_function(function_name)
        return sorted(self._reverse_adjacency[node_id])

    def get_all_callees(
        self,
        function_name: str,
        *,
        include_self: bool = False,
    ) -> list[str]:
        """Return all transitively reachable callees."""
        node_id = self._resolve_function(function_name)

        visited = self._traverse(
            node_id,
            self._adjacency,
        )

        if not include_self:
            visited.discard(node_id)

        return sorted(visited)

    def get_all_callers(
        self,
        function_name: str,
        *,
        include_self: bool = False,
    ) -> list[str]:
        """Return all transitively dependent callers."""
        node_id = self._resolve_function(function_name)

        visited = self._traverse(
            node_id,
            self._reverse_adjacency,
        )

        if not include_self:
            visited.discard(node_id)

        return sorted(visited)

    def find_path(
        self,
        source: str,
        target: str,
    ) -> list[str] | None:
        """Return a shortest deterministic path between two functions."""
        source_id = self._resolve_function(source)
        target_id = self._resolve_function(target)

        if source_id == target_id:
            return [source_id]

        queue = deque([source_id])
        parents: dict[str, str | None] = {source_id: None}

        while queue:
            current = queue.popleft()

            for neighbor in sorted(self._adjacency[current]):
                if neighbor in parents:
                    continue

                parents[neighbor] = current

                if neighbor == target_id:
                    path: list[str] = []
                    current_node: str | None = target_id

                    while current_node is not None:
                        path.append(current_node)
                        current_node = parents[current_node]

                    return list(reversed(path))

                queue.append(neighbor)

        return None

    def get_isolated_functions(self) -> list[str]:
        """Return functions without incoming or outgoing graph edges."""
        return sorted(
            node_id
            for node_id in self._nodes
            if not self._adjacency[node_id]
            and not self._reverse_adjacency[node_id]
        )

    def get_reachable_functions(
        self,
        entry_points: Iterable[str],
    ) -> list[str]:
        """Return functions reachable from one or more entry points."""
        starts = {
            self._resolve_function(name)
            for name in entry_points
        }

        visited: set[str] = set()
        queue = deque(sorted(starts))

        while queue:
            current = queue.popleft()

            if current in visited:
                continue

            visited.add(current)

            for neighbor in sorted(self._adjacency[current]):
                if neighbor not in visited:
                    queue.append(neighbor)

        return sorted(visited)

    def _traverse(
        self,
        start: str,
        adjacency: dict[str, set[str]],
    ) -> set[str]:
        """Iteratively traverse a directed graph."""
        visited = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbor in sorted(adjacency[current]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return visited

    def _resolve_function(self, function_name: str) -> str:
        """Resolve a node ID or an unambiguous qualified function name."""
        if not isinstance(function_name, str) or not function_name.strip():
            raise ValueError("function_name must be a non-empty string")

        # Prefer an exact globally unique node ID.
        if function_name in self._nodes:
            return function_name

        # Allow a readable qualified name when it is unique.
        matches = self._name_index.get(function_name, [])

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            raise ValueError(
                f"ambiguous function name: {function_name!r}; "
                f"use one of these node IDs: {matches}"
            )

        raise ValueError(
            f"function does not exist in graph: {function_name!r}"
        )
