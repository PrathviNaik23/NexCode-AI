"""AST-based identification of changed Python symbols and top-level statements."""
from __future__ import annotations

import ast
from collections.abc import Sequence

from intelligence.ast_engine.analyzer import analyze_module
from intelligence.ast_engine.models import ClassInfo, FunctionInfo, ModuleInfo, SyntaxErrorInfo
from intelligence.ast_engine.parser import SourceParseError, parse_source
from intelligence.test_engine.project import module_name_from_path

from .models import (
    ChangedSymbol,
    ChangedSymbolKind,
    FileChangeStatus,
    FileSymbolAnalysis,
    ParsedFileDiff,
    PatchCompleteness,
)


def analyze_file_symbols(
    file_diff: ParsedFileDiff,
    *,
    head_source: str | None = None,
    base_source: str | None = None,
    module_name: str | None = None,
) -> FileSymbolAnalysis:
    """Identify Python functions, classes, methods, nested functions, and top-level statements affected by a diff."""
    if not isinstance(file_diff, ParsedFileDiff):
        raise TypeError("file_diff must be a ParsedFileDiff")

    resolved_module = module_name or module_name_from_path(file_diff.file_path)

    if file_diff.is_binary or file_diff.patch_completeness is PatchCompleteness.BINARY:
        return FileSymbolAnalysis(
            file_path=file_diff.file_path,
            module_name=resolved_module,
            status=file_diff.status,
            patch_completeness=file_diff.patch_completeness,
            analyzed=False,
            source_side="none",
            warnings=["binary file cannot be parsed for Python symbols"],
        )

    if file_diff.patch_completeness in {PatchCompleteness.MISSING, PatchCompleteness.MALFORMED}:
        return FileSymbolAnalysis(
            file_path=file_diff.file_path,
            module_name=resolved_module,
            status=file_diff.status,
            patch_completeness=file_diff.patch_completeness,
            analyzed=False,
            source_side="none",
            warnings=[f"patch is {file_diff.patch_completeness.value}; symbol analysis skipped"],
        )

    if file_diff.status is FileChangeStatus.DELETED:
        source = base_source
        source_side = "base"
        target_lines = sorted(set(file_diff.deleted_lines))
    else:
        source = head_source
        source_side = "head"
        target_lines = sorted(set(file_diff.added_lines) | set(file_diff.deletion_anchors))

    if source is None:
        return FileSymbolAnalysis(
            file_path=file_diff.file_path,
            module_name=resolved_module,
            status=file_diff.status,
            patch_completeness=file_diff.patch_completeness,
            analyzed=False,
            source_side="none",
            warnings=[f"{source_side} source unavailable for {file_diff.file_path}"],
        )

    if not isinstance(source, str):
        raise TypeError("source must be a string or None")

    try:
        parsed_ast = parse_source(source, file_path=file_diff.file_path)
    except SourceParseError as error:
        return FileSymbolAnalysis(
            file_path=file_diff.file_path,
            module_name=resolved_module,
            status=file_diff.status,
            patch_completeness=file_diff.patch_completeness,
            analyzed=False,
            source_side=source_side,
            syntax_error=SyntaxErrorInfo(
                message=error.message,
                line_number=error.line_number,
                column_offset=error.column_offset,
                end_line_number=error.end_line_number,
                end_column_offset=error.end_column_offset,
                source_line=error.source_line,
            ),
            warnings=[f"Python syntax error prevented symbol analysis: {error.message}"],
        )

    module_info: ModuleInfo = analyze_module(
        parsed_ast,
        relative_file_path=file_diff.file_path,
        module_name=resolved_module,
    )

    changed_symbols = identify_changed_symbols(
        parsed_ast=parsed_ast,
        module_info=module_info,
        changed_lines=target_lines,
    )

    warnings: list[str] = []
    if file_diff.patch_completeness is PatchCompleteness.TRUNCATED:
        warnings.append("patch was truncated; changed symbol coverage may be incomplete")

    return FileSymbolAnalysis(
        file_path=file_diff.file_path,
        module_name=resolved_module,
        status=file_diff.status,
        patch_completeness=file_diff.patch_completeness,
        analyzed=True,
        source_side=source_side,
        changed_symbols=changed_symbols,
        module_info=module_info,
        warnings=warnings,
    )


def identify_changed_symbols(
    *,
    parsed_ast: ast.Module,
    module_info: ModuleInfo,
    changed_lines: Sequence[int],
) -> list[ChangedSymbol]:
    """Match 1-based changed line numbers against AST engine symbols and top-level statements."""
    if not changed_lines:
        return []
    line_set = sorted(set(changed_lines))
    decorator_starts = _collect_decorator_starts(parsed_ast)
    symbols: list[ChangedSymbol] = []

    for func in module_info.functions:
        _collect_function_matches(
            func=func,
            file_path=module_info.relative_file_path,
            module_name=module_info.module_name,
            parent_name=None,
            is_method=False,
            is_nested=False,
            line_set=line_set,
            decorator_starts=decorator_starts,
            out=symbols,
        )

    for cls in module_info.classes:
        _collect_class_matches(
            cls=cls,
            file_path=module_info.relative_file_path,
            module_name=module_info.module_name,
            parent_name=None,
            line_set=line_set,
            decorator_starts=decorator_starts,
            out=symbols,
        )

    for statement in parsed_ast.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = statement.lineno
        end = getattr(statement, "end_lineno", None) or start
        hits = [line for line in line_set if start <= line <= end]
        if not hits:
            continue
        stmt_name = _top_level_statement_name(statement)
        qualified = (
            f"<module>:L{start}" if start == end else f"<module>:L{start}-L{end}"
        )
        symbols.append(
            ChangedSymbol(
                file_path=module_info.relative_file_path,
                module_name=module_info.module_name,
                name=stmt_name,
                qualified_name=qualified,
                kind=ChangedSymbolKind.TOP_LEVEL_STATEMENT,
                line_number=start,
                end_line_number=end,
                parent_name=None,
                changed_lines=hits,
            )
        )

    symbols.sort(
        key=lambda item: (
            item.file_path,
            item.line_number,
            item.end_line_number,
            item.kind.value,
            item.qualified_name,
        )
    )
    return symbols


def _collect_decorator_starts(parsed_ast: ast.Module) -> dict[tuple[str, int], int]:
    starts: dict[tuple[str, int], int] = {}

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node.decorator_list:
                starts[(node.name, node.lineno)] = min(
                    node.lineno, *(dec.lineno for dec in node.decorator_list)
                )
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if node.decorator_list:
                starts[(node.name, node.lineno)] = min(
                    node.lineno, *(dec.lineno for dec in node.decorator_list)
                )
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            if node.decorator_list:
                starts[(node.name, node.lineno)] = min(
                    node.lineno, *(dec.lineno for dec in node.decorator_list)
                )
            self.generic_visit(node)

    Visitor().visit(parsed_ast)
    return starts


def _collect_function_matches(
    *,
    func: FunctionInfo,
    file_path: str,
    module_name: str,
    parent_name: str | None,
    is_method: bool,
    is_nested: bool,
    line_set: list[int],
    decorator_starts: dict[tuple[str, int], int],
    out: list[ChangedSymbol],
) -> None:
    start = decorator_starts.get((func.name, func.line_number), func.line_number)
    end = func.end_line_number or func.line_number
    qualified = f"{parent_name}.{func.name}" if parent_name else func.name
    hits = [line for line in line_set if start <= line <= end]
    if hits:
        if is_nested:
            kind = (
                ChangedSymbolKind.ASYNC_NESTED_FUNCTION
                if func.is_async
                else ChangedSymbolKind.NESTED_FUNCTION
            )
        elif is_method:
            kind = (
                ChangedSymbolKind.ASYNC_METHOD
                if func.is_async
                else ChangedSymbolKind.METHOD
            )
        else:
            kind = (
                ChangedSymbolKind.ASYNC_FUNCTION
                if func.is_async
                else ChangedSymbolKind.FUNCTION
            )
        out.append(
            ChangedSymbol(
                file_path=file_path,
                module_name=module_name,
                name=func.name,
                qualified_name=qualified,
                kind=kind,
                line_number=start,
                end_line_number=end,
                parent_name=parent_name,
                changed_lines=hits,
                decorators=list(func.decorators),
            )
        )
    for nested in func.nested_functions:
        _collect_function_matches(
            func=nested,
            file_path=file_path,
            module_name=module_name,
            parent_name=qualified,
            is_method=False,
            is_nested=True,
            line_set=line_set,
            decorator_starts=decorator_starts,
            out=out,
        )


def _collect_class_matches(
    *,
    cls: ClassInfo,
    file_path: str,
    module_name: str,
    parent_name: str | None,
    line_set: list[int],
    decorator_starts: dict[tuple[str, int], int],
    out: list[ChangedSymbol],
) -> None:
    start = decorator_starts.get((cls.name, cls.line_number), cls.line_number)
    end = cls.end_line_number or cls.line_number
    qualified = f"{parent_name}.{cls.name}" if parent_name else cls.name
    hits = [line for line in line_set if start <= line <= end]
    if hits:
        out.append(
            ChangedSymbol(
                file_path=file_path,
                module_name=module_name,
                name=cls.name,
                qualified_name=qualified,
                kind=ChangedSymbolKind.CLASS,
                line_number=start,
                end_line_number=end,
                parent_name=parent_name,
                changed_lines=hits,
                decorators=list(cls.decorators),
            )
        )
    for method in cls.methods:
        _collect_function_matches(
            func=method,
            file_path=file_path,
            module_name=module_name,
            parent_name=qualified,
            is_method=True,
            is_nested=False,
            line_set=line_set,
            decorator_starts=decorator_starts,
            out=out,
        )
    for nested_class in cls.nested_classes:
        _collect_class_matches(
            cls=nested_class,
            file_path=file_path,
            module_name=module_name,
            parent_name=qualified,
            line_set=line_set,
            decorator_starts=decorator_starts,
            out=out,
        )


def _top_level_statement_name(statement: ast.stmt) -> str:
    if isinstance(statement, ast.Assign):
        targets = [ast.unparse(target) for target in statement.targets]
        if targets:
            return ", ".join(targets)
    elif isinstance(statement, ast.AnnAssign):
        return ast.unparse(statement.target)
    elif isinstance(statement, ast.AugAssign):
        return ast.unparse(statement.target)
    elif isinstance(statement, ast.Import):
        names = [alias.asname or alias.name for alias in statement.names]
        return f"import {', '.join(names)}"
    elif isinstance(statement, ast.ImportFrom):
        module = f"{'.' * statement.level}{statement.module or ''}"
        return f"from {module} import ..."
    return type(statement).__name__.lower()
