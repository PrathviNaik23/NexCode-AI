
"""Build deterministic function-level call graphs from AST analysis."""

from __future__ import annotations

from intelligence.ast_engine.models import (
    ClassInfo,
    CodeIntelligence,
    FunctionCallReference,
    FunctionInfo,
    ModuleInfo,
)

from .models import (
    FunctionCodeGraphInfo,
    FunctionEdge,
    FunctionNode,
    UnresolvedCall,
)


class FunctionGraphBuilder:
    """Build a conservative function call graph from AST intelligence."""

    def __init__(self, intelligence: CodeIntelligence) -> None:
        if not isinstance(intelligence, CodeIntelligence):
            raise TypeError("intelligence must be a CodeIntelligence instance")

        self._intelligence = intelligence

        # All internal graph indexes use globally qualified node IDs.
        self._nodes: dict[str, FunctionNode] = {}

        # Maps module names to their function definitions.
        self._module_functions: dict[str, dict[str, str]] = {}

        # Only module-level functions are eligible for bare-name resolution.
        self._module_level_functions: dict[str, dict[str, str]] = {}

        self._edges: set[
            tuple[str, str, str, str, int | None]
        ] = set()

        self._unresolved: set[
            tuple[str, str, str, int | None, str]
        ] = set()

        self._build_nodes()

    def _build_nodes(self) -> None:
        """Register all functions, methods, and nested definitions."""
        for module in self._intelligence.modules:
            self._module_functions.setdefault(module.module_name, {})
            self._module_level_functions.setdefault(module.module_name, {})

            for function in module.functions:
                self._register_function(
                    module=module,
                    function=function,
                    qualified_name=function.name,
                    module_level=True,
                )

            for class_info in module.classes:
                self._register_class(
                    module=module,
                    class_info=class_info,
                    qualified_name=class_info.name,
                )

    def _register_function(
        self,
        module: ModuleInfo,
        function: FunctionInfo,
        qualified_name: str,
        *,
        module_level: bool = False,
    ) -> None:
        """Register a function and recursively register nested functions."""
        node = FunctionNode(
            qualified_name=qualified_name,
            module_name=module.module_name,
            file_path=module.relative_file_path,
            line_number=function.line_number,
            is_async=function.is_async,
        )

        self._add_node(node)

        if module_level:
            self._module_level_functions[module.module_name][
                function.name
            ] = node.node_id

        for nested in function.nested_functions:
            self._register_function(
                module=module,
                function=nested,
                qualified_name=f"{qualified_name}.{nested.name}",
            )

    def _register_class(
        self,
        module: ModuleInfo,
        class_info: ClassInfo,
        qualified_name: str,
    ) -> None:
        """Register class methods and recursively register nested classes."""
        for method in class_info.methods:
            self._register_function(
                module=module,
                function=method,
                qualified_name=f"{qualified_name}.{method.name}",
            )

        for nested_class in class_info.nested_classes:
            self._register_class(
                module=module,
                class_info=nested_class,
                qualified_name=f"{qualified_name}.{nested_class.name}",
            )

    def _add_node(self, node: FunctionNode) -> None:
        """Add a node while rejecting conflicting identities."""
        node_id = node.node_id

        existing = self._nodes.get(node_id)

        if existing is not None:
            raise ValueError(
                f"duplicate function identity: {node_id!r}"
            )

        self._nodes[node_id] = node

        module_functions = self._module_functions.setdefault(
            node.module_name, {}
        )

        module_functions[node.qualified_name] = node_id

    def _resolve_call(
        self,
        reference: FunctionCallReference,
    ) -> str | None:
        """Resolve an unambiguous module-level bare-name function call."""
        if reference.kind != "name_call":
            return None

        # Restrict resolution to module-level functions. A class method
        # must not be selected merely because its short name matches.
        return self._module_level_functions.get(
            reference.source_module, {}
        ).get(reference.target)

    def _process_reference(
        self,
        reference: FunctionCallReference,
    ) -> None:
        """Convert a call reference into a resolved edge or unresolved record."""
        caller_id = (
            f"{reference.source_module}::{reference.caller}"
        )

        if caller_id not in self._nodes:
            self._add_unresolved(reference)
            return

        callee_id = self._resolve_call(reference)

        if callee_id is None:
            self._add_unresolved(reference)
            return

        callee_node = self._nodes[callee_id]

        self._edges.add(
            (
                reference.caller,
                callee_node.qualified_name,
                reference.source_module,
                callee_node.module_name,
                reference.line_number,
            )
        )

    def _add_unresolved(
        self,
        reference: FunctionCallReference,
    ) -> None:
        """Preserve a call that cannot be safely resolved."""
        self._unresolved.add(
            (
                reference.caller,
                reference.target,
                reference.source_module,
                reference.line_number,
                reference.kind,
            )
        )

    def _collect_references(self) -> list[FunctionCallReference]:
        """Merge repository and module references without duplication."""
        references: dict[
            tuple[str, str, str, int | None, str],
            FunctionCallReference,
        ] = {}

        all_references = list(self._intelligence.call_references)

        for module in self._intelligence.modules:
            all_references.extend(module.call_references)

        for reference in all_references:
            key = (
                reference.source_module,
                reference.caller,
                reference.target,
                reference.line_number,
                reference.kind,
            )
            references[key] = reference

        return [
            references[key]
            for key in sorted(references)
        ]

    def build(self) -> FunctionCodeGraphInfo:
        """Build and return a deterministic graph snapshot."""
        self._edges.clear()
        self._unresolved.clear()

        for reference in self._collect_references():
            self._process_reference(reference)

        nodes = sorted(
            self._nodes.values(),
            key=lambda node: node.node_id,
        )

        edges = [
            FunctionEdge(
                caller=caller,
                callee=callee,
                source_module=caller_module,
                callee_module=callee_module,
                line_number=line,
            )
            for (
                caller,
                callee,
                caller_module,
                callee_module,
                line,
            ) in sorted(
                self._edges,
                key=lambda edge: (
                    edge[2],
                    edge[0],
                    edge[3],
                    edge[1],
                    edge[4] or 0,
                ),
            )
        ]

        unresolved = [
            UnresolvedCall(
                caller=caller,
                target=target,
                source_module=module,
                line_number=line,
                kind=kind,
            )
            for caller, target, module, line, kind in sorted(
                self._unresolved,
                key=lambda call: (
                    call[2],
                    call[0],
                    call[1],
                    call[3] or 0,
                    call[4],
                ),
            )
        ]

        return FunctionCodeGraphInfo(
            nodes=nodes,
            edges=edges,
            unresolved_calls=unresolved,
        )


def build_function_graph(
    intelligence: CodeIntelligence,
) -> FunctionCodeGraphInfo:
    """Build and serialize a function-level graph."""
    return FunctionGraphBuilder(intelligence).build()
