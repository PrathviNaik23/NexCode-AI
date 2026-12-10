
"""Typed data contracts for function-level code graph analysis."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class CodeGraphModel(BaseModel):
    """Base model with strict validation for code graph records."""

    model_config = ConfigDict(extra="forbid", strict=True)


class FunctionNode(CodeGraphModel):
    """A function or method represented in the call graph."""

    qualified_name: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1)
    is_async: bool = False

    @computed_field
    @property
    def node_id(self) -> str:
        """Return a deterministic identity unique within the repository."""
        return f"{self.module_name}::{self.qualified_name}"


class FunctionEdge(CodeGraphModel):
    """A resolved call between two uniquely identified functions."""

    caller: str = Field(..., min_length=1)
    callee: str = Field(..., min_length=1)
    source_module: str = Field(..., min_length=1)
    callee_module: str | None = Field(default=None, min_length=1)
    line_number: int | None = Field(default=None, ge=1)

    @computed_field
    @property
    def caller_id(self) -> str:
        """Return the unique identity of the calling function."""
        return f"{self.source_module}::{self.caller}"

    @computed_field
    @property
    def callee_id(self) -> str:
        """Return the unique identity of the called function."""
        module = self.callee_module or self.source_module
        return f"{module}::{self.callee}"


class UnresolvedCall(CodeGraphModel):
    """A call reference that could not be reliably resolved."""

    caller: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    source_module: str = Field(..., min_length=1)
    line_number: int | None = Field(default=None, ge=1)
    kind: str = Field(..., min_length=1)


class FunctionCodeGraphInfo(CodeGraphModel):
    """Serializable snapshot of the function-level code graph."""

    nodes: list[FunctionNode] = Field(default_factory=list)
    edges: list[FunctionEdge] = Field(default_factory=list)
    unresolved_calls: list[UnresolvedCall] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> FunctionCodeGraphInfo:
        """Ensure every graph edge references valid, unique nodes."""

        node_ids = [node.node_id for node in self.nodes]
        known_node_ids = set(node_ids)

        # Node identities must be unique.
        if len(node_ids) != len(known_node_ids):
            raise ValueError(
                "duplicate function node IDs are not allowed"
            )

        # Every edge must reference existing nodes.
        seen_edges: set[tuple[str, str, int | None]] = set()

        for edge in self.edges:
            if edge.caller_id not in known_node_ids:
                raise ValueError(
                    f"edge references unknown caller node: "
                    f"{edge.caller_id!r}"
                )

            if edge.callee_id not in known_node_ids:
                raise ValueError(
                    f"edge references unknown callee node: "
                    f"{edge.callee_id!r}"
                )

            # Reject exact duplicate edges while allowing multiple
            # calls between the same functions on different lines.
            edge_identity = (
                edge.caller_id,
                edge.callee_id,
                edge.line_number,
            )

            if edge_identity in seen_edges:
                raise ValueError(
                    f"duplicate function edge is not allowed: "
                    f"{edge_identity!r}"
                )

            seen_edges.add(edge_identity)

        return self
