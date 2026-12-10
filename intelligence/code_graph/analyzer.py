
"""High-level intelligence analysis for function call graphs."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from .models import FunctionCodeGraphInfo


DEFAULT_ENTRY_POINT_NAMES = frozenset(
    {
        "main",
        "app",
        "cli",
        "manage",
    }
)


class FunctionGraphAnalyzer:
    """Analyze function graph structure and identify potential entry points."""

    def __init__(
        self,
        graph: FunctionCodeGraphInfo,
        *,
        entry_point_names: Iterable[str] = DEFAULT_ENTRY_POINT_NAMES,
        excluded_functions: Iterable[str] = (),
    ) -> None:
        if not isinstance(graph, FunctionCodeGraphInfo):
            raise TypeError(
                "graph must be a FunctionCodeGraphInfo instance"
            )

        self._graph = graph

        self._entry_point_names = self._validate_names(
            entry_point_names,
            "entry_point_names",
        )

        self._excluded_functions = self._validate_names(
            excluded_functions,
            "excluded_functions",
        )

        self._nodes = {
            node.node_id: node
            for node in graph.nodes
        }

        self._incoming: dict[str, set[str]] = {
            node_id: set()
            for node_id in self._nodes
        }

        self._outgoing: dict[str, set[str]] = {
            node_id: set()
            for node_id in self._nodes
        }

        self._build_indexes()

    @staticmethod
    def _validate_names(
        names: Iterable[str],
        argument_name: str,
    ) -> frozenset[str]:
        """Validate and normalize configured function names."""
        if isinstance(names, str):
            raise TypeError(
                f"{argument_name} must be an iterable of names, "
                "not a single string"
            )

        try:
            iterator = iter(names)
        except TypeError as exc:
            raise TypeError(
                f"{argument_name} must be iterable"
            ) from exc

        validated: set[str] = set()

        for name in iterator:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"{argument_name} must contain non-empty strings"
                )

            validated.add(name.strip())

        return frozenset(validated)

    def _build_indexes(self) -> None:
        """Build incoming and outgoing adjacency indexes."""
        for edge in self._graph.edges:
            self._outgoing[edge.caller_id].add(edge.callee_id)
            self._incoming[edge.callee_id].add(edge.caller_id)

    def detect_entry_points(self) -> list[str]:
        """Return potential entry points using graph and name heuristics."""
        candidates: set[str] = set()

        for node_id, node in self._nodes.items():
            if self._is_excluded(node_id, node.qualified_name):
                continue

            short_name = node.qualified_name.rsplit(".", 1)[-1]

            if (
                not self._incoming[node_id]
                or short_name in self._entry_point_names
            ):
                candidates.add(node_id)

        return sorted(candidates)

    def get_entry_point_details(self) -> list[dict[str, object]]:
        """Return entry-point candidates with detection explanations."""
        results: list[dict[str, object]] = []

        for node_id in self.detect_entry_points():
            node = self._nodes[node_id]
            reasons: list[str] = []

            if not self._incoming[node_id]:
                reasons.append("no_incoming_calls")

            short_name = node.qualified_name.rsplit(".", 1)[-1]

            if short_name in self._entry_point_names:
                reasons.append("configured_entry_point_name")

            results.append(
                {
                    "node_id": node_id,
                    "qualified_name": node.qualified_name,
                    "module_name": node.module_name,
                    "file_path": node.file_path,
                    "line_number": node.line_number,
                    "reasons": reasons,
                }
            )

        return results

    def get_incoming_calls(self, function_name: str) -> list[str]:
        """Return direct callers of a function."""
        node_id = self._resolve_function(function_name)
        return sorted(self._incoming[node_id])

    def get_outgoing_calls(self, function_name: str) -> list[str]:
        """Return direct callees of a function."""
        node_id = self._resolve_function(function_name)
        return sorted(self._outgoing[node_id])

    def get_unreachable_functions(
        self,
        entry_points: Iterable[str],
    ) -> list[str]:
        """Return functions not reachable from supplied entry points."""
        starts = self._resolve_entry_points(entry_points)
        reachable = self._traverse(starts, self._outgoing)

        return sorted(set(self._nodes) - reachable)

    def get_upstream_impact(self, function_name: str) -> list[str]:
        """Return all direct and indirect callers of a function."""
        node_id = self._resolve_function(function_name)

        impacted = self._traverse(
            {node_id},
            self._incoming,
        )

        impacted.discard(node_id)

        return sorted(impacted)

    def get_downstream_impact(self, function_name: str) -> list[str]:
        """Return all direct and indirect callees of a function."""
        node_id = self._resolve_function(function_name)

        impacted = self._traverse(
            {node_id},
            self._outgoing,
        )

        impacted.discard(node_id)

        return sorted(impacted)

    def get_dead_code_candidates(
        self,
        entry_points: Iterable[str],
    ) -> list[dict[str, object]]:
        """
        Identify potential dead-code candidates.

        This is a heuristic classification, not proof that a function
        is safe to delete. Dynamic calls, callbacks, framework routes,
        reflection, and external entry points may not appear in the graph.
        """
        starts = self._resolve_entry_points(entry_points)
        reachable = self._traverse(starts, self._outgoing)

        candidates: list[dict[str, object]] = []

        for node_id, node in self._nodes.items():
            if node_id in reachable:
                continue

            if self._is_excluded(node_id, node.qualified_name):
                continue

            has_incoming_calls = bool(self._incoming[node_id])

            reasons = ["not_reachable_from_entry_points"]

            if not has_incoming_calls:
                reasons.append("no_incoming_calls")

            candidates.append(
                {
                    "node_id": node_id,
                    "qualified_name": node.qualified_name,
                    "module_name": node.module_name,
                    "file_path": node.file_path,
                    "line_number": node.line_number,
                    "classification": "potential_dead_code",
                    "confidence": (
                        "low" if has_incoming_calls else "medium"
                    ),
                    "reasons": reasons,
                }
            )

        return sorted(
            candidates,
            key=lambda candidate: str(candidate["node_id"]),
        )

    def get_graph_metrics(
        self,
        entry_points: Iterable[str] | None = None,
    ) -> dict[str, int | float | None]:
        """
        Return structural metrics for the function call graph.

        Reachability metrics are calculated only when explicit entry
        points are supplied. Entry-point detection is heuristic.
        """
        node_count = len(self._nodes)
        edge_count = len(self._graph.edges)

        in_degrees = {
            node_id: len(self._incoming[node_id])
            for node_id in self._nodes
        }

        out_degrees = {
            node_id: len(self._outgoing[node_id])
            for node_id in self._nodes
        }

        isolated_count = sum(
            1
            for node_id in self._nodes
            if in_degrees[node_id] == 0
            and out_degrees[node_id] == 0
        )

        average_in_degree = (
            sum(in_degrees.values()) / node_count
            if node_count
            else 0.0
        )

        average_out_degree = (
            sum(out_degrees.values()) / node_count
            if node_count
            else 0.0
        )

        metrics: dict[str, int | float | None] = {
            "node_count": node_count,
            "edge_count": edge_count,
            "isolated_function_count": isolated_count,
            "entry_point_count": len(self.detect_entry_points()),
            "max_in_degree": max(in_degrees.values(), default=0),
            "max_out_degree": max(out_degrees.values(), default=0),
            "average_in_degree": average_in_degree,
            "average_out_degree": average_out_degree,
            "reachable_function_count": None,
            "unreachable_function_count": None,
        }

        if entry_points is not None:
            starts = self._resolve_entry_points(entry_points)
            reachable = self._traverse(starts, self._outgoing)

            metrics["reachable_function_count"] = len(reachable)
            metrics["unreachable_function_count"] = (
                node_count - len(reachable)
            )

        return metrics

    def _resolve_entry_points(
        self,
        entry_points: Iterable[str],
    ) -> set[str]:
        """Validate and resolve one or more entry points."""
        if isinstance(entry_points, str):
            raise TypeError(
                "entry_points must be an iterable of function names, "
                "not a single string"
            )

        try:
            iterator = iter(entry_points)
        except TypeError as exc:
            raise TypeError(
                "entry_points must be an iterable of function names"
            ) from exc

        starts = {
            self._resolve_function(name)
            for name in iterator
        }

        if not starts:
            raise ValueError(
                "at least one entry point must be provided"
            )

        return starts

    @staticmethod
    def _traverse(
        starts: set[str],
        adjacency: dict[str, set[str]],
    ) -> set[str]:
        """Traverse a directed graph iteratively from multiple start nodes."""
        visited: set[str] = set()
        queue = deque(sorted(starts))

        while queue:
            current = queue.popleft()

            if current in visited:
                continue

            visited.add(current)

            for neighbor in sorted(adjacency[current]):
                if neighbor not in visited:
                    queue.append(neighbor)

        return visited

    def _is_excluded(
        self,
        node_id: str,
        qualified_name: str,
    ) -> bool:
        """Check whether a function is explicitly excluded."""
        return (
            node_id in self._excluded_functions
            or qualified_name in self._excluded_functions
        )

    def _resolve_function(self, function_name: str) -> str:
        """Resolve a node ID or an unambiguous qualified function name."""
        if not isinstance(function_name, str) or not function_name.strip():
            raise ValueError(
                "function_name must be a non-empty string"
            )

        if function_name in self._nodes:
            return function_name

        matches = [
            node_id
            for node_id, node in self._nodes.items()
            if node.qualified_name == function_name
        ]

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            raise ValueError(
                f"ambiguous function name: {function_name!r}; "
                "use a globally qualified node ID"
            )

        raise ValueError(
            f"function does not exist in graph: {function_name!r}"
        )
