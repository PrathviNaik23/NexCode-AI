
"""Convert Python module ASTs into the project's typed structure models."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from .models import (
    ClassInfo,
    FunctionArgument,
    FunctionCallReference,
    FunctionInfo,
    ImportInfo,
    ImportedName,
    ModuleInfo,
)


class ASTAnalysisError(ValueError):
    """Raised when an AST cannot be represented by the structure models."""


def analyze_module(
    module: ast.Module,
    relative_file_path: str,
    module_name: str,
) -> ModuleInfo:
    """Analyze module-level imports, functions, classes, and function calls.

    The analyzer inspects syntax only. It never imports or executes source code.
    Call references are recorded as discovered expressions, not resolved
    internal function relationships.
    """
    if not isinstance(module, ast.Module):
        raise TypeError("module must be an ast.Module")
    if not isinstance(relative_file_path, str) or not relative_file_path:
        raise ValueError("relative_file_path must be a non-empty string")
    if not isinstance(module_name, str) or not module_name:
        raise ValueError("module_name must be a non-empty string")

    imports: list[ImportInfo] = []
    functions: list[FunctionInfo] = []
    classes: list[ClassInfo] = []
    call_references: list[FunctionCallReference] = []

    for statement in _statements(module.body, "module body"):
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            imports.extend(_analyze_import(statement))

        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_analyze_function(statement))
            call_references.extend(
                _collect_function_tree_calls(
                    statement,
                    module_name,
                    statement.name,
                )
            )

        elif isinstance(statement, ast.ClassDef):
            classes.append(_analyze_class(statement))
            call_references.extend(
                _collect_class_function_calls(
                    statement,
                    module_name,
                )
            )

    return ModuleInfo(
        relative_file_path=relative_file_path,
        module_name=module_name,
        imports=imports,
        functions=functions,
        classes=classes,
        call_references=call_references,
    )


def _statements(body: object, context: str) -> list[ast.stmt]:
    """Validate a node body's statement sequence before walking it."""
    if not isinstance(body, list):
        raise ASTAnalysisError(
            f"Malformed AST: {context} must be a statement list"
        )

    if any(not isinstance(statement, ast.stmt) for statement in body):
        raise ASTAnalysisError(
            f"Malformed AST: {context} contains a non-statement node"
        )

    return body


def _analyze_import(node: ast.Import | ast.ImportFrom) -> list[ImportInfo]:
    """Convert one import statement into one record per imported module/name."""
    line_number = _line_number(node, "import")

    if isinstance(node, ast.Import):
        if not isinstance(node.names, list) or not node.names:
            raise ASTAnalysisError(
                "Malformed AST: import statement has no aliases"
            )

        result: list[ImportInfo] = []

        for alias in node.names:
            if not isinstance(alias, ast.alias) or not isinstance(alias.name, str):
                raise ASTAnalysisError(
                    "Malformed AST: import contains an invalid alias"
                )

            result.append(
                ImportInfo(
                    module=alias.name,
                    imported_names=[
                        ImportedName(name=alias.name, alias=alias.asname)
                    ],
                    line_number=line_number,
                )
            )

        return result

    if not isinstance(node.names, list) or not node.names:
        raise ASTAnalysisError(
            "Malformed AST: from-import statement has no aliases"
        )

    if node.module is not None and not isinstance(node.module, str):
        raise ASTAnalysisError(
            "Malformed AST: from-import module must be text or None"
        )

    if not isinstance(node.level, int) or node.level < 0:
        raise ASTAnalysisError(
            "Malformed AST: relative import level must be non-negative"
        )

    imported_names: list[ImportedName] = []

    for alias in node.names:
        if not isinstance(alias, ast.alias) or not isinstance(alias.name, str):
            raise ASTAnalysisError(
                "Malformed AST: from-import contains an invalid alias"
            )

        imported_names.append(
            ImportedName(name=alias.name, alias=alias.asname)
        )

    return [
        ImportInfo(
            module=node.module,
            imported_names=imported_names,
            relative_level=node.level,
            line_number=line_number,
        )
    ]


def _analyze_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> FunctionInfo:
    """Analyze a function and its directly nested function definitions."""
    name = getattr(node, "name", None)

    if not isinstance(name, str) or not name:
        raise ASTAnalysisError(
            "Malformed AST: function name must be non-empty text"
        )

    arguments = getattr(node, "args", None)
    body = _statements(
        getattr(node, "body", None),
        f"function {name!r} body",
    )
    decorator_list = getattr(node, "decorator_list", None)
    returns = getattr(node, "returns", None)

    if not isinstance(arguments, ast.arguments):
        raise ASTAnalysisError(
            f"Malformed AST: function {name!r} has invalid arguments"
        )

    return_annotation = (
        _render_expression(returns) if returns is not None else None
    )

    return FunctionInfo(
        name=name,
        line_number=_line_number(node, f"function {name!r}"),
        end_line_number=_end_line_number(node),
        arguments=_analyze_arguments(arguments),
        return_annotation=return_annotation,
        decorators=_analyze_decorators(decorator_list),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        nested_functions=_collect_nested_functions(body),
    )


def _analyze_arguments(
    arguments: ast.arguments,
) -> list[FunctionArgument]:
    """Classify function parameters and capture annotations/default presence."""
    if not isinstance(arguments, ast.arguments):
        raise ASTAnalysisError(
            "Malformed AST: function arguments are invalid"
        )

    positional_only = _validate_args(
        arguments.posonlyargs,
        "positional-only",
    )
    positional = _validate_args(
        arguments.args,
        "positional",
    )

    defaults = arguments.defaults

    if (
        not isinstance(defaults, list)
        or len(defaults) > len(positional_only) + len(positional)
    ):
        raise ASTAnalysisError(
            "Malformed AST: invalid positional argument defaults"
        )

    default_start = (
        len(positional_only) + len(positional) - len(defaults)
    )

    result: list[FunctionArgument] = []
    all_positional = positional_only + positional

    for index, argument in enumerate(all_positional):
        kind = (
            "positional_only"
            if index < len(positional_only)
            else "positional_or_keyword"
        )

        result.append(
            _argument(
                argument,
                kind,
                has_default=index >= default_start,
            )
        )

    if arguments.vararg is not None:
        result.append(
            _argument(arguments.vararg, "variadic_positional")
        )

    keyword_only = _validate_args(
        arguments.kwonlyargs,
        "keyword-only",
    )
    keyword_defaults = arguments.kw_defaults

    if (
        not isinstance(keyword_defaults, list)
        or len(keyword_defaults) != len(keyword_only)
    ):
        raise ASTAnalysisError(
            "Malformed AST: invalid keyword-only argument defaults"
        )

    for argument, default in zip(
        keyword_only,
        keyword_defaults,
        strict=True,
    ):
        result.append(
            _argument(
                argument,
                "keyword_only",
                has_default=default is not None,
            )
        )

    if arguments.kwarg is not None:
        result.append(
            _argument(arguments.kwarg, "variadic_keyword")
        )

    return result


def _validate_args(
    arguments: object,
    label: str,
) -> list[ast.arg]:
    """Validate a function argument collection."""
    if not isinstance(arguments, list) or any(
        not isinstance(argument, ast.arg)
        for argument in arguments
    ):
        raise ASTAnalysisError(
            f"Malformed AST: {label} arguments are invalid"
        )

    return arguments


def _argument(
    argument: ast.arg,
    kind: str,
    *,
    has_default: bool = False,
) -> FunctionArgument:
    """Convert an AST argument into a typed argument model."""
    if not isinstance(argument.arg, str) or not argument.arg:
        raise ASTAnalysisError(
            "Malformed AST: argument name must be non-empty text"
        )

    annotation = (
        _render_expression(argument.annotation)
        if argument.annotation is not None
        else None
    )

    return FunctionArgument(
        name=argument.arg,
        kind=kind,
        annotation=annotation,
        has_default=has_default,
    )


def _analyze_decorators(decorators: object) -> list[str]:
    """Render decorators as source-level expressions without evaluating them."""
    if not isinstance(decorators, list) or any(
        not isinstance(decorator, ast.expr)
        for decorator in decorators
    ):
        raise ASTAnalysisError(
            "Malformed AST: decorators must be expressions"
        )

    return [
        _render_expression(decorator)
        for decorator in decorators
    ]


def _collect_nested_functions(
    body: Iterable[ast.stmt],
) -> list[FunctionInfo]:
    """Find nested functions while assigning deeper functions to their parent."""
    found: list[FunctionInfo] = []

    class NestedFunctionVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            found.append(_analyze_function(node))

        def visit_AsyncFunctionDef(
            self,
            node: ast.AsyncFunctionDef,
        ) -> None:
            found.append(_analyze_function(node))

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            # Nested class contents are represented by ClassInfo.
            return

    visitor = NestedFunctionVisitor()

    for statement in body:
        if not isinstance(statement, ast.stmt):
            raise ASTAnalysisError(
                "Malformed AST: function body contains a non-statement"
            )

        visitor.visit(statement)

    return found


def _analyze_class(node: ast.ClassDef) -> ClassInfo:
    """Analyze class bases, decorators, methods, and nested class definitions."""
    name = getattr(node, "name", None)

    if not isinstance(name, str) or not name:
        raise ASTAnalysisError(
            "Malformed AST: class name must be non-empty text"
        )

    bases = getattr(node, "bases", None)

    if not isinstance(bases, list) or any(
        not isinstance(base, ast.expr)
        for base in bases
    ):
        raise ASTAnalysisError(
            "Malformed AST: class bases must be expressions"
        )

    methods: list[FunctionInfo] = []
    nested_classes: list[ClassInfo] = []

    body = _statements(
        getattr(node, "body", None),
        f"class {name!r} body",
    )

    for statement in body:
        if isinstance(
            statement,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            methods.append(_analyze_function(statement))

        elif isinstance(statement, ast.ClassDef):
            nested_classes.append(_analyze_class(statement))

    return ClassInfo(
        name=name,
        line_number=_line_number(node, f"class {name!r}"),
        end_line_number=_end_line_number(node),
        base_classes=[
            _render_expression(base)
            for base in bases
        ],
        decorators=_analyze_decorators(
            getattr(node, "decorator_list", None)
        ),
        methods=methods,
        nested_classes=nested_classes,
    )


def _collect_function_calls(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_name: str,
    caller_name: str,
) -> list[FunctionCallReference]:
    """Collect calls inside one function, excluding nested scopes."""
    references: list[FunctionCallReference] = []

    class CallVisitor(ast.NodeVisitor):
        def visit_Call(self, call_node: ast.Call) -> None:
            if isinstance(call_node.func, ast.Name):
                target = call_node.func.id
                kind = "name_call"

            elif isinstance(call_node.func, ast.Attribute):
                target = _render_expression(call_node.func)
                kind = "attribute_call"

            else:
                target = _render_expression(call_node.func)
                kind = "dynamic_call"

            references.append(
                FunctionCallReference(
                    source_module=module_name,
                    caller=caller_name,
                    target=target,
                    line_number=_line_number(
                        call_node,
                        "function call",
                    ),
                    kind=kind,
                )
            )

            self.generic_visit(call_node)

        def visit_FunctionDef(self, nested_node: ast.FunctionDef) -> None:
            # Nested functions are collected separately.
            return

        def visit_AsyncFunctionDef(
            self,
            nested_node: ast.AsyncFunctionDef,
        ) -> None:
            # Nested functions are collected separately.
            return

        def visit_ClassDef(self, class_node: ast.ClassDef) -> None:
            # Class methods are collected separately.
            return

    visitor = CallVisitor()

    for statement in _statements(
        getattr(node, "body", None),
        f"function {caller_name!r} body",
    ):
        visitor.visit(statement)

    return references


def _collect_function_tree_calls(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_name: str,
    caller_name: str,
) -> list[FunctionCallReference]:
    """Collect calls from a function and all its nested functions."""
    references = _collect_function_calls(
        node,
        module_name,
        caller_name,
    )

    class NestedFunctionVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, nested_node: ast.FunctionDef) -> None:
            references.extend(
                _collect_function_tree_calls(
                    nested_node,
                    module_name,
                    f"{caller_name}.{nested_node.name}",
                )
            )

        def visit_AsyncFunctionDef(
            self,
            nested_node: ast.AsyncFunctionDef,
        ) -> None:
            references.extend(
                _collect_function_tree_calls(
                    nested_node,
                    module_name,
                    f"{caller_name}.{nested_node.name}",
                )
            )

        def visit_ClassDef(self, class_node: ast.ClassDef) -> None:
            # Nested class methods are handled by the class collector.
            return

    visitor = NestedFunctionVisitor()

    for statement in _statements(
        getattr(node, "body", None),
        f"function {caller_name!r} body",
    ):
        visitor.visit(statement)

    return references


def _collect_class_function_calls(
    node: ast.ClassDef,
    module_name: str,
    parent_name: str = "",
) -> list[FunctionCallReference]:
    """Collect calls from class methods and nested classes."""
    class_name = (
        f"{parent_name}.{node.name}"
        if parent_name
        else node.name
    )

    references: list[FunctionCallReference] = []

    for statement in _statements(
        getattr(node, "body", None),
        f"class {class_name!r} body",
    ):
        if isinstance(
            statement,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            references.extend(
                _collect_function_tree_calls(
                    statement,
                    module_name,
                    f"{class_name}.{statement.name}",
                )
            )

        elif isinstance(statement, ast.ClassDef):
            references.extend(
                _collect_class_function_calls(
                    statement,
                    module_name,
                    class_name,
                )
            )

    return references


def _line_number(node: ast.AST, context: str) -> int:
    """Return a validated one-based source line number."""
    line_number = getattr(node, "lineno", None)

    if not isinstance(line_number, int) or line_number < 1:
        raise ASTAnalysisError(
            f"Malformed AST: {context} has no valid line number"
        )

    return line_number


def _end_line_number(node: ast.AST) -> int | None:
    """Return a validated inclusive ending line number."""
    end_line_number = getattr(node, "end_lineno", None)

    if end_line_number is None:
        return None

    if not isinstance(end_line_number, int) or end_line_number < 1:
        raise ASTAnalysisError(
            "Malformed AST: invalid end line number"
        )

    return end_line_number


def _render_expression(expression: ast.expr) -> str:
    """Render an expression without executing it, falling back to an AST dump."""
    try:
        return ast.unparse(expression)

    except (AttributeError, RecursionError, TypeError, ValueError):
        try:
            return ast.dump(
                expression,
                include_attributes=False,
            )

        except (
            AttributeError,
            RecursionError,
            TypeError,
            ValueError,
        ) as error:
            raise ASTAnalysisError(
                "Unable to render malformed AST expression"
            ) from error
