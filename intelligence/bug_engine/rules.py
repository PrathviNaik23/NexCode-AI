"""Independent deterministic AST rules for common Python defects."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from typing import ClassVar, Protocol

from .models import BugCategory, BugConfidence, BugFinding, BugSeverity


class BugRule(Protocol):
    """Contract implemented by each independently runnable AST rule."""

    rule_id: str
    severity: BugSeverity
    category: BugCategory
    description: str

    def analyze(self, module: ast.Module, relative_file_path: str) -> Iterable[BugFinding]:
        """Return findings for one already parsed module."""


class _RuleBase:
    rule_id: ClassVar[str]
    severity: ClassVar[BugSeverity]
    category: ClassVar[BugCategory]
    confidence: ClassVar[BugConfidence]
    description: ClassVar[str]

    def finding(
        self,
        node: ast.AST,
        relative_file_path: str,
        message: str,
        *,
        evidence: str | None = None,
        symbol_name: str | None = None,
    ) -> BugFinding:
        """Build a finding with consistent rule metadata and source position."""
        return BugFinding(
            rule_id=self.rule_id,
            severity=self.severity,
            category=self.category,
            message=message,
            relative_file_path=relative_file_path,
            line_number=max(1, int(getattr(node, "lineno", 1))),
            column_offset=max(0, int(getattr(node, "col_offset", 0))),
            evidence=evidence if evidence is not None else _evidence(node),
            confidence=self.confidence,
            symbol_name=symbol_name,
        )


class BareExceptRule(_RuleBase):
    """Detect a handler that catches every BaseException."""

    rule_id = "PY001"
    severity = BugSeverity.MEDIUM
    category = BugCategory.EXCEPTION_HANDLING
    confidence = BugConfidence.HIGH
    description = "Avoid bare except clauses that catch BaseException."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        return [
            self.finding(node, relative_file_path, "Bare except catches BaseException and can hide unexpected failures.", evidence="except:")
            for node in ast.walk(module)
            if isinstance(node, ast.ExceptHandler) and node.type is None
        ]


class MutableDefaultArgumentRule(_RuleBase):
    """Detect mutable values shared through function default arguments."""

    rule_id = "PY002"
    severity = BugSeverity.HIGH
    category = BugCategory.PYTHON_BEST_PRACTICE
    confidence = BugConfidence.HIGH
    description = "Use None or another immutable default instead of shared mutable defaults."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        shadowed = _defined_names(module)
        findings: list[BugFinding] = []
        for function in ast.walk(module):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            positional = [*function.args.posonlyargs, *function.args.args]
            default_pairs = zip(positional[len(positional) - len(function.args.defaults):], function.args.defaults)
            for argument, default in default_pairs:
                if _is_mutable_default(default, shadowed):
                    findings.append(self.finding(
                        default,
                        relative_file_path,
                        f"Mutable default for argument {argument.arg!r} is shared between calls.",
                        symbol_name=function.name,
                    ))
            for argument, default in zip(function.args.kwonlyargs, function.args.kw_defaults):
                if default is not None and _is_mutable_default(default, shadowed):
                    findings.append(self.finding(
                        default,
                        relative_file_path,
                        f"Mutable default for argument {argument.arg!r} is shared between calls.",
                        symbol_name=function.name,
                    ))
        return findings


class UnusedImportRule(_RuleBase):
    """Detect import bindings with no load reference in the analyzed module."""

    rule_id = "PY003"
    severity = BugSeverity.LOW
    category = BugCategory.CODE_QUALITY
    confidence = BugConfidence.MEDIUM
    description = "Remove imported bindings that are never referenced in the module."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        loaded_names = {
            node.id
            for node in ast.walk(module)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        findings: list[BugFinding] = []
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    binding = alias.asname or alias.name.split(".", maxsplit=1)[0]
                    if binding not in loaded_names:
                        findings.append(self.finding(
                            alias, relative_file_path,
                            f"Imported name {binding!r} is not referenced in this module.",
                            evidence=_evidence(alias), symbol_name=binding,
                        ))
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    binding = alias.asname or alias.name
                    if binding not in loaded_names:
                        findings.append(self.finding(
                            alias, relative_file_path,
                            f"Imported name {binding!r} is not referenced in this module.",
                            evidence=_evidence(alias), symbol_name=binding,
                        ))
        return findings


class _ScopedDefinitionVisitor(ast.NodeVisitor):
    """Collect repeated function or class names independently per lexical scope."""

    def __init__(self, rule: _RuleBase, path: str, target_type: type[ast.AST]) -> None:
        self.rule = rule
        self.path = path
        self.target_type = target_type
        self.scopes: list[dict[str, ast.AST]] = [{}]
        self.findings: list[BugFinding] = []

    def _record(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        if not isinstance(node, self.target_type):
            return
        previous = self.scopes[-1].get(node.name)
        if previous is not None:
            kind = "function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class"
            self.findings.append(self.rule.finding(
                node, self.path,
                f"Duplicate {kind} definition {node.name!r} replaces an earlier definition in the same scope.",
                symbol_name=node.name,
            ))
        self.scopes[-1][node.name] = node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node)
        self._visit_function_header(node)
        self.scopes.append({})
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _visit_function_header(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        for argument in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            if argument.annotation is not None:
                self.visit(argument.annotation)
        if node.args.vararg and node.args.vararg.annotation:
            self.visit(node.args.vararg.annotation)
        if node.args.kwarg and node.args.kwarg.annotation:
            self.visit(node.args.kwarg.annotation)
        if node.returns is not None:
            self.visit(node.returns)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node)
        for expression in (*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)):
            self.visit(expression)
        self.scopes.append({})
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()


class DuplicateFunctionDefinitionRule(_RuleBase):
    """Detect repeated function names within the same lexical scope."""

    rule_id = "PY004"
    severity = BugSeverity.MEDIUM
    category = BugCategory.CORRECTNESS
    confidence = BugConfidence.HIGH
    description = "Avoid redefining a function in the same scope."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        visitor = _ScopedDefinitionVisitor(self, relative_file_path, (ast.FunctionDef, ast.AsyncFunctionDef))
        for statement in module.body:
            visitor.visit(statement)
        return visitor.findings


class DuplicateClassDefinitionRule(_RuleBase):
    """Detect repeated class names within the same lexical scope."""

    rule_id = "PY005"
    severity = BugSeverity.MEDIUM
    category = BugCategory.CORRECTNESS
    confidence = BugConfidence.HIGH
    description = "Avoid redefining a class in the same scope."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        visitor = _ScopedDefinitionVisitor(self, relative_file_path, ast.ClassDef)
        for statement in module.body:
            visitor.visit(statement)
        return visitor.findings


_CURATED_BUILTINS = frozenset({
    "list", "dict", "set", "str", "int", "float", "bool", "len", "sum",
    "min", "max", "open", "input", "id", "type", "range", "object",
    "super", "Exception",
})


class _BuiltinBindingVisitor(ast.NodeVisitor):
    """Find builtin-named bindings in module and function scopes, excluding class attrs."""

    def __init__(self) -> None:
        self.scopes = ["module"]
        self.bindings: list[tuple[str, ast.AST]] = []

    def _record(self, name: str, node: ast.AST) -> None:
        if name in _CURATED_BUILTINS and self.scopes[-1] in {"module", "function"}:
            self.bindings.append((name, node))

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._record(node.id, node)

    def visit_arg(self, node: ast.arg) -> None:
        self._record(node.arg, node)
        if node.annotation is not None:
            self.visit(node.annotation)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node.name, node)
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        self.scopes.append("function")
        for argument in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            self.visit(argument)
        if node.args.vararg:
            self.visit(node.args.vararg)
        if node.args.kwarg:
            self.visit(node.args.kwarg)
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node.name, node)
        for expression in (*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)):
            self.visit(expression)
        self.scopes.append("class")
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in (*node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        self.scopes.append("function")
        for argument in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            self.visit(argument)
        if node.args.vararg:
            self.visit(node.args.vararg)
        if node.args.kwarg:
            self.visit(node.args.kwarg)
        self.visit(node.body)
        self.scopes.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.asname or alias.name.split(".", maxsplit=1)[0], alias)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self._record(alias.asname or alias.name, alias)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._record(node.name, node)
        for statement in node.body:
            self.visit(statement)

    def _visit_comprehension(self, node: ast.AST, generators: list[ast.comprehension], values: list[ast.AST]) -> None:
        if generators:
            self.visit(generators[0].iter)
        self.scopes.append("comprehension")
        for index, generator in enumerate(generators):
            self.visit(generator.target)
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)
        self.scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node, node.generators, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node, node.generators, [node.key, node.value])


class ShadowedBuiltinRule(_RuleBase):
    """Detect selected builtin names rebound in module or function scopes."""

    rule_id = "PY006"
    severity = BugSeverity.LOW
    category = BugCategory.MAINTAINABILITY
    confidence = BugConfidence.HIGH
    description = "Avoid rebinding commonly used Python builtin names."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        visitor = _BuiltinBindingVisitor()
        visitor.visit(module)
        findings: list[BugFinding] = []
        seen: set[tuple[str, int, int]] = set()
        for name, node in visitor.bindings:
            key = (name, int(getattr(node, "lineno", 1)), int(getattr(node, "col_offset", 0)))
            if key in seen:
                continue
            seen.add(key)
            findings.append(self.finding(
                node, relative_file_path,
                f"Binding {name!r} shadows a commonly used Python builtin.",
                symbol_name=name,
            ))
        return findings


class UnreachableCodeRule(_RuleBase):
    """Detect statements following an unconditional transfer in one block."""

    rule_id = "PY007"
    severity = BugSeverity.MEDIUM
    category = BugCategory.CORRECTNESS
    confidence = BugConfidence.HIGH
    description = "Remove statements after return, raise, break, or continue in the same block."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        visitor = _UnreachableVisitor(self, relative_file_path)
        visitor.visit(module)
        return visitor.findings


class _UnreachableVisitor(ast.NodeVisitor):
    def __init__(self, rule: _RuleBase, path: str) -> None:
        self.rule = rule
        self.path = path
        self.findings: list[BugFinding] = []

    def _block(self, statements: list[ast.stmt]) -> None:
        unreachable = False
        for statement in statements:
            if unreachable:
                self.findings.append(self.rule.finding(
                    statement, self.path,
                    "Statement is unreachable after an unconditional control-flow transfer.",
                ))
            self.visit(statement)
            if isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                unreachable = True

    def visit_Module(self, node: ast.Module) -> None:
        self._block(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        self._block(node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expression in (*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)):
            self.visit(expression)
        self._block(node.body)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._block(node.body)
        self._block(node.orelse)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.target)
        self.visit(node.iter)
        self._block(node.body)
        self._block(node.orelse)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._block(node.body)
        self._block(node.orelse)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self.visit(item.optional_vars)
        self._block(node.body)

    visit_AsyncWith = visit_With

    def visit_Try(self, node: ast.Try) -> None:
        self._block(node.body)
        for handler in node.handlers:
            self.visit(handler.type) if handler.type else None
            self._block(handler.body)
        self._block(node.orelse)
        self._block(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        for case in node.cases:
            if case.guard:
                self.visit(case.guard)
            self._block(case.body)


class EmptyExceptRule(_RuleBase):
    """Detect exception handlers containing no action beyond pass/ellipsis/docstring."""

    rule_id = "PY008"
    severity = BugSeverity.LOW
    category = BugCategory.EXCEPTION_HANDLING
    confidence = BugConfidence.HIGH
    description = "Avoid suppressing an exception without meaningful handling."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        findings: list[BugFinding] = []
        for node in ast.walk(module):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if all(_is_ignorable_handler_statement(statement) for statement in node.body):
                kind = "all exceptions" if node.type is None else "this exception"
                findings.append(self.finding(
                    node, relative_file_path,
                    f"Handler silently suppresses {kind} without meaningful handling.",
                    evidence="except:" if node.type is None else f"except {_evidence(node.type)}:",
                ))
        return findings


class ComparisonToNoneRule(_RuleBase):
    """Prefer identity comparisons for None."""

    rule_id = "PY009"
    severity = BugSeverity.LOW
    category = BugCategory.PYTHON_BEST_PRACTICE
    confidence = BugConfidence.HIGH
    description = "Use 'is None' or 'is not None' rather than equality comparisons."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        findings: list[BugFinding] = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            if any(
                isinstance(operator, (ast.Eq, ast.NotEq))
                and (isinstance(operands[index], ast.Constant) and operands[index].value is None
                     or isinstance(operands[index + 1], ast.Constant) and operands[index + 1].value is None)
                for index, operator in enumerate(node.ops)
            ):
                findings.append(self.finding(
                    node, relative_file_path,
                    "Compare with None using 'is None' or 'is not None'.",
                ))
        return findings


class AssertInProductionRule(_RuleBase):
    """Warn that assert statements can be removed by Python optimization."""

    rule_id = "PY010"
    severity = BugSeverity.INFO
    category = BugCategory.MAINTAINABILITY
    confidence = BugConfidence.MEDIUM
    description = "Assertions are not reliable runtime validation under optimized Python."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[BugFinding]:
        return [
            self.finding(
                node, relative_file_path,
                "Python assertions can be disabled with optimization; do not rely on them for runtime validation.",
            )
            for node in ast.walk(module)
            if isinstance(node, ast.Assert)
        ]


def default_bug_rules() -> tuple[BugRule, ...]:
    """Create a fresh immutable ordered set of built-in analysis rules."""
    return (
        BareExceptRule(),
        MutableDefaultArgumentRule(),
        UnusedImportRule(),
        DuplicateFunctionDefinitionRule(),
        DuplicateClassDefinitionRule(),
        ShadowedBuiltinRule(),
        UnreachableCodeRule(),
        EmptyExceptRule(),
        ComparisonToNoneRule(),
        AssertInProductionRule(),
    )


def _evidence(node: ast.AST) -> str | None:
    try:
        text = ast.unparse(node)
    except (AttributeError, TypeError, ValueError):
        return None
    return text[:160]


def _defined_names(module: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.update(argument.arg for argument in _all_arguments(node.args))
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".", maxsplit=1)[0])
    return names


def _all_arguments(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg:
        result.append(arguments.vararg)
    if arguments.kwarg:
        result.append(arguments.kwarg)
    return result


def _is_mutable_default(node: ast.AST, shadowed_names: set[str]) -> bool:
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    if isinstance(node, ast.Tuple):
        return any(_is_mutable_default(element, shadowed_names) for element in node.elts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"list", "dict", "set"}
        and node.func.id not in shadowed_names
    ):
        return True
    return False


def _is_ignorable_handler_statement(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
        return statement.value.value is Ellipsis or isinstance(statement.value.value, str)
    return False
