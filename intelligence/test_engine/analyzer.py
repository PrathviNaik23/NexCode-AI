"""Static pytest/unittest discovery and repository-level test analysis."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from intelligence.ast_engine.parser import SourceParseError, parse_source
from intelligence.bug_engine.models import BugFinding
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.security_engine.models import SecurityFinding

from .collector import TestAnalysisError, collect_test_files
from .models import (
    ParseIssueKind, TestAnalysis, TestCaseInfo, TestConfidence, TestFileAnalysis,
    TestFileInfo, TestFixtureInfo, TestFramework, TestParseIssue, TestTarget, TestType,
)
from .project import ProjectIndex, build_project_index, module_name_from_path
from .coverage import analyze_test_gaps
from .planner import create_test_generation_plan
from .relevance import find_relevant_tests


_NON_PROJECT_ROOTS = frozenset({
    "abc", "argparse", "asyncio", "collections", "contextlib", "copy", "csv",
    "dataclasses", "datetime", "decimal", "email", "enum", "functools", "glob",
    "hashlib", "http", "importlib", "io", "itertools", "json", "logging", "math",
    "mock", "os", "pathlib", "pickle", "platform", "random", "re", "secrets",
    "shutil", "socket", "sqlite3", "statistics", "string", "subprocess", "sys",
    "tempfile", "time", "timeit", "traceback", "typing", "unittest", "urllib",
    "uuid", "warnings", "weakref", "xml", "yaml", "pytest", "requests", "numpy",
    "pandas", "django", "flask", "fastapi", "sqlalchemy", "pydantic",
})


def analyze_test_file(
    source: str,
    relative_file_path: str,
    *,
    project_sources: Mapping[str, str] | None = None,
) -> TestFileAnalysis:
    """Analyze one test file and preserve syntax limitations as structured data."""
    _validate_relative_file(relative_file_path)
    if not isinstance(source, str):
        raise TestAnalysisError("source must be a string")
    return _analyze_test_file(source, relative_file_path, build_project_index(project_sources))


def analyze_test_sources(
    test_sources: Mapping[str, str],
    repository_root: str,
    *,
    project_sources: Mapping[str, str] | None = None,
    affected_modules: Iterable[str] = (),
    affected_function: str | None = None,
    affected_class: str | None = None,
    impact_analysis: ImpactAnalysis | None = None,
    dependency_graph: DependencyGraph | None = None,
    findings: Iterable[BugFinding | SecurityFinding] = (),
    discovered_files: Iterable[TestFileInfo] = (),
    parse_issues: Iterable[TestParseIssue] = (),
    project_index: ProjectIndex | None = None,
    parsed_test_modules: Mapping[str, ast.Module] | None = None,
    preparsed_issues: Mapping[str, TestParseIssue] | None = None,
) -> TestAnalysis:
    """Analyze caller-provided tests and source inventory in one static pass."""
    if not isinstance(repository_root, str) or not repository_root.strip():
        raise TestAnalysisError("repository_root must be a non-empty string")
    if not isinstance(test_sources, Mapping):
        raise TestAnalysisError("test_sources must map relative file paths to source strings")
    if any(not isinstance(path, str) or not isinstance(source, str) for path, source in test_sources.items()):
        raise TestAnalysisError("test_sources must contain relative path and source strings")
    if project_index is not None:
        if not isinstance(project_index, ProjectIndex) or project_sources is not None:
            raise TestAnalysisError("project_index must be a ProjectIndex and cannot be combined with project_sources")
    else:
        project_index = build_project_index(project_sources)
    parsed_tests = {} if parsed_test_modules is None else parsed_test_modules
    if not isinstance(parsed_tests, Mapping) or any(
        not isinstance(path, str) or not isinstance(module, ast.Module)
        for path, module in parsed_tests.items()
    ):
        raise TestAnalysisError("parsed_test_modules must map relative paths to ast.Module values")
    known_issues = {} if preparsed_issues is None else preparsed_issues
    if not isinstance(known_issues, Mapping) or any(
        not isinstance(path, str) or not isinstance(issue, TestParseIssue)
        for path, issue in known_issues.items()
    ):
        raise TestAnalysisError("preparsed_issues must map relative paths to TestParseIssue values")
    files = list(discovered_files)
    tests: list[TestCaseInfo] = []
    fixtures: list[TestFixtureInfo] = []
    issues = [*project_index.parse_issues, *parse_issues]
    existing_paths = {file.file_path for file in files}
    for path in sorted(test_sources):
        _validate_relative_file(path)
        if path in known_issues:
            analyzed = TestFileAnalysis(file_path=path, parse_issue=known_issues[path])
        else:
            analyzed = _analyze_test_file(test_sources[path], path, project_index, parsed_tests.get(path))
        tests.extend(analyzed.tests)
        fixtures.extend(analyzed.fixtures)
        if analyzed.parse_issue is not None:
            issues.append(analyzed.parse_issue)
            for file_index, file_info in enumerate(files):
                if file_info.file_path == path:
                    files[file_index] = file_info.model_copy(update={"parse_issue": analyzed.parse_issue})
                    break
        if path not in existing_paths:
            files.append(TestFileInfo(
                file_path=path,
                module_name=module_name_from_path(path),
                source_available=True,
                parse_issue=analyzed.parse_issue,
            ))
    files.sort(key=lambda item: item.file_path)
    tests.sort(key=lambda item: (item.file_path, item.line_number, item.test_id))
    fixtures.sort(key=lambda item: (item.file_path, item.line_number, item.name))

    module_values = list(affected_modules)
    if any(not isinstance(module, str) or not module.strip() for module in module_values):
        raise TestAnalysisError("affected_modules must contain non-empty module names")
    requested_modules = sorted(set(module_values))
    if affected_function is not None and (not isinstance(affected_function, str) or not affected_function.strip()):
        raise TestAnalysisError("affected_function must be a non-empty string")
    if affected_class is not None and (not isinstance(affected_class, str) or not affected_class.strip()):
        raise TestAnalysisError("affected_class must be a non-empty string")
    if dependency_graph is not None and not isinstance(dependency_graph, DependencyGraph):
        raise TestAnalysisError("dependency_graph must be a DependencyGraph")
    if impact_analysis is not None and not isinstance(impact_analysis, ImpactAnalysis):
        raise TestAnalysisError("impact_analysis must be an ImpactAnalysis")
    finding_list = list(findings)
    module_paths = {name: module.file_path for name, module in project_index.modules.items()}
    relevance_modules = set(requested_modules)
    for symbol in (affected_function, affected_class):
        if symbol and "." in symbol:
            candidate = symbol.rsplit(".", maxsplit=1)[0]
            if candidate in project_index.modules:
                relevance_modules.add(candidate)
    relevant = find_relevant_tests(
        tests,
        target_modules=sorted(relevance_modules),
        target_function=affected_function,
        target_class=affected_class,
        impact_analysis=impact_analysis,
        dependency_graph=dependency_graph,
        findings=finding_list,
        module_file_paths=module_paths,
    ) if relevance_modules or affected_function or affected_class or impact_analysis is not None or finding_list else []

    gaps = analyze_test_gaps(
        project_index,
        tests,
        affected_modules=requested_modules or None,
        affected_functions=[affected_function] if affected_function else (),
        affected_classes=[affected_class] if affected_class else (),
        findings=finding_list,
        module_file_paths=module_paths,
        impact_analysis=impact_analysis,
    )
    plans = create_test_generation_plan(gaps)
    issues.sort(key=lambda item: (item.file_path, item.kind.value, item.message))
    return TestAnalysis(
        repository_root=repository_root,
        test_files=files,
        tests=tests,
        fixtures=fixtures,
        relevant_tests=relevant,
        coverage_gaps=gaps,
        generation_plans=plans,
        parse_issues=issues,
    )


def analyze_tests(
    repository_root: str,
    *,
    project_sources: Mapping[str, str] | None = None,
    affected_modules: Iterable[str] = (),
    affected_function: str | None = None,
    affected_class: str | None = None,
    impact_analysis: ImpactAnalysis | None = None,
    dependency_graph: DependencyGraph | None = None,
    findings: Iterable[BugFinding | SecurityFinding] = (),
) -> TestAnalysis:
    """Discover repository tests and statically analyze them without execution."""
    collected = collect_test_files(repository_root)
    sources = {item.file_path: item.source for item in collected if item.source is not None}
    file_infos: list[TestFileInfo] = []
    collection_issues: list[TestParseIssue] = []
    for item in collected:
        issue = None
        if item.issue_kind is not None:
            issue = TestParseIssue(
                file_path=item.file_path,
                kind=item.issue_kind,
                message=item.issue_message or "Test file could not be read.",
            )
            collection_issues.append(issue)
        file_infos.append(TestFileInfo(
            file_path=item.file_path,
            module_name=item.module_name,
            source_available=item.source is not None,
            parse_issue=issue,
        ))
    return analyze_test_sources(
        sources, repository_root, project_sources=project_sources,
        affected_modules=affected_modules, affected_function=affected_function,
        affected_class=affected_class, impact_analysis=impact_analysis,
        dependency_graph=dependency_graph, findings=findings,
        discovered_files=file_infos, parse_issues=collection_issues,
    )


def _analyze_test_file(
    source: str, file_path: str, project_index: ProjectIndex,
    parsed_module: ast.Module | None = None,
) -> TestFileAnalysis:
    test_module_name = module_name_from_path(file_path)
    if parsed_module is not None:
        module = parsed_module
    else:
        try:
            module = parse_source(source, file_path=file_path)
        except SourceParseError as error:
            return TestFileAnalysis(file_path=file_path, parse_issue=TestParseIssue(
                file_path=file_path,
                kind=ParseIssueKind.PARSE_ERROR,
                message=str(error),
                line_number=error.line_number,
            ))
    bindings = _collect_imports(module, test_module_name, project_index)
    fixture_nodes = [
        node for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _fixture_decorator(node, bindings)
    ]
    fixture_names = {node.name for node in fixture_nodes}
    fixtures = [TestFixtureInfo(
        fixture_id=f"{file_path}::{node.name}@L{node.lineno}",
        name=node.name,
        file_path=file_path,
        module_name=test_module_name,
        line_number=node.lineno,
        scope=_fixture_scope(node),
        markers=_markers(node.decorator_list, bindings),
    ) for node in fixture_nodes]

    candidates: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, TestFramework, list[str]]] = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            candidates.append((node, node.name, TestFramework.PYTEST, []))
        elif isinstance(node, ast.ClassDef):
            is_unittest = _is_unittest_case(node, bindings)
            if not is_unittest and not node.name.startswith("Test"):
                continue
            framework = TestFramework.UNITTEST if is_unittest else TestFramework.PYTEST
            class_markers = _markers(node.decorator_list, bindings)
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name.startswith("test_"):
                    candidates.append((method, f"{node.name}.{method.name}", framework, class_markers))

    tests = []
    for function, qualified_name, framework, class_markers in candidates:
        targets, imported_modules = _targets_for_test(function, bindings, project_index)
        markers = sorted(set(class_markers) | set(_markers(function.decorator_list, bindings)))
        fixtures_used = sorted(fixture_names & {arg.arg for arg in _arguments(function.args)})
        tests.append(TestCaseInfo(
            test_id=f"{file_path}::{qualified_name}@L{function.lineno}",
            file_path=file_path,
            module_name=test_module_name,
            test_name=qualified_name,
            test_type=_test_type(file_path),
            framework=framework,
            line_number=function.lineno,
            targets=targets,
            imported_modules=sorted(imported_modules),
            markers=markers,
            fixture_names=fixtures_used,
        ))
    tests.sort(key=lambda item: (item.line_number, item.test_id))
    fixtures.sort(key=lambda item: (item.line_number, item.name))
    return TestFileAnalysis(file_path=file_path, tests=tests, fixtures=fixtures)


@dataclass(frozen=True, slots=True)
class _ImportBindings:
    modules: dict[str, str]
    module_imports: dict[str, str]
    symbols: dict[str, tuple[str, str]]
    project_symbols: frozenset[str]
    imported_modules: frozenset[str]


def _collect_imports(module: ast.Module, test_module_name: str, index: ProjectIndex) -> _ImportBindings:
    modules: dict[str, str] = {}
    module_imports: dict[str, str] = {}
    symbols: dict[str, tuple[str, str]] = {}
    project_symbols: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                binding = alias.asname or alias.name.split(".", maxsplit=1)[0]
                target_module = alias.name if alias.asname else binding
                modules[binding] = target_module if alias.asname else binding
                module_imports[binding] = target_module
                if _is_project_module(alias.name, index):
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            target_module = _resolve_import_from(node, test_module_name)
            if not target_module:
                continue
            is_project = _is_project_module(target_module, index)
            if is_project:
                imported.add(target_module)
            for alias in node.names:
                if alias.name != "*":
                    local_name = alias.asname or alias.name
                    child_module = f"{target_module}.{alias.name}"
                    if child_module in index.modules:
                        modules[local_name] = child_module
                        module_imports[local_name] = child_module
                        imported.add(child_module)
                        continue
                    symbols[local_name] = (target_module, alias.name)
                    if is_project:
                        project_symbols.add(local_name)
    return _ImportBindings(modules, module_imports, symbols, frozenset(project_symbols), frozenset(imported))


def _targets_for_test(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    bindings: _ImportBindings,
    index: ProjectIndex,
) -> tuple[list[TestTarget], set[str]]:
    targets: dict[tuple[str, str, str, str, str], TestTarget] = {}
    imported: set[str] = set()
    nodes = list(ast.walk(function))
    loaded = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    for local in loaded:
        imported_module = bindings.module_imports.get(local)
        if imported_module is not None and imported_module in bindings.imported_modules:
            imported.add(imported_module)
        imported_symbol = bindings.symbols.get(local)
        if imported_symbol is None or local not in bindings.project_symbols:
            continue
        module_name, symbol = imported_symbol
        imported.add(module_name)
        target = _symbol_target(module_name, symbol, index)
        if target is not None:
            targets[_target_key(target)] = target
        elif any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == local for node in nodes):
            weak = TestTarget(
                module_name=module_name,
                function_name=f"{module_name}.{symbol}",
                confidence=TestConfidence.MEDIUM,
            )
            targets.setdefault(_target_key(weak), weak)
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        qualified = _resolve_test_expression(node.func, bindings)
        if not qualified:
            continue
        module_name, symbol_path = _split_target_path(qualified, index, bindings)
        if module_name is None:
            continue
        imported.add(module_name)
        target = _symbol_target(module_name, symbol_path, index)
        if target is not None:
            targets[_target_key(target)] = target
        elif symbol_path:
            weak = TestTarget(
                module_name=module_name,
                function_name=f"{module_name}.{symbol_path}",
                confidence=TestConfidence.LOW,
            )
            targets.setdefault(_target_key(weak), weak)
    return sorted(targets.values(), key=_target_key), imported


def _symbol_target(module_name: str, symbol_path: str, index: ProjectIndex) -> TestTarget | None:
    project = index.modules.get(module_name)
    if project is None or not symbol_path:
        return None
    parts = symbol_path.split(".")
    first = parts[0]
    class_node = next((
        node for node in project.module.body
        if isinstance(node, ast.ClassDef) and node.name == first
    ), None)
    function_node = next((
        node for node in project.module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == first
    ), None)
    if class_node is not None:
        class_name = f"{module_name}.{first}"
        if len(parts) == 1:
            return TestTarget(
                module_name=module_name, file_path=project.file_path, class_name=class_name,
                confidence=TestConfidence.HIGH, line_number=class_node.lineno,
                end_line_number=getattr(class_node, "end_lineno", None),
            )
        method = next((
            node for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[1]
        ), None)
        if method is not None:
            return TestTarget(
                module_name=module_name, file_path=project.file_path,
                function_name=f"{class_name}.{parts[1]}", class_name=class_name,
                confidence=TestConfidence.HIGH, line_number=method.lineno,
                end_line_number=getattr(method, "end_lineno", None),
            )
    if function_node is not None and len(parts) == 1:
        return TestTarget(
            module_name=module_name, file_path=project.file_path,
            function_name=f"{module_name}.{first}", confidence=TestConfidence.HIGH,
            line_number=function_node.lineno, end_line_number=getattr(function_node, "end_lineno", None),
        )
    return None


def _resolve_test_expression(expression: ast.AST, bindings: _ImportBindings) -> str | None:
    if isinstance(expression, ast.Name):
        if expression.id in bindings.symbols:
            module_name, symbol = bindings.symbols[expression.id]
            return f"{module_name}.{symbol}"
        return bindings.modules.get(expression.id)
    if isinstance(expression, ast.Attribute):
        parent = _resolve_test_expression(expression.value, bindings)
        return f"{parent}.{expression.attr}" if parent else None
    return None


def _split_target_path(qualified: str, index: ProjectIndex, bindings: _ImportBindings) -> tuple[str | None, str]:
    candidates = [
        module for module in index.modules
        if qualified == module or qualified.startswith(module + ".")
    ]
    candidates.extend(
        module for module in bindings.imported_modules
        if qualified == module or qualified.startswith(module + ".")
    )
    if not candidates:
        return None, ""
    module_name = max(set(candidates), key=lambda item: (len(item), item))
    return module_name, qualified[len(module_name):].lstrip(".")


def _is_project_module(module_name: str, index: ProjectIndex) -> bool:
    if index.supplied:
        return any(
            module_name == name or name.startswith(module_name + ".") or module_name.startswith(name + ".")
            for name in index.modules
        )
    root = module_name.lstrip(".").split(".", maxsplit=1)[0]
    return bool(root) and root not in _NON_PROJECT_ROOTS


def _resolve_import_from(node: ast.ImportFrom, current_module: str) -> str | None:
    if node.level == 0:
        return node.module
    package = current_module.split(".")[:-1]
    remove = node.level - 1
    if remove > len(package):
        return None
    if remove:
        package = package[:-remove]
    if node.module:
        package.extend(node.module.split("."))
    return ".".join(package) or None


def _is_unittest_case(node: ast.ClassDef, bindings: _ImportBindings) -> bool:
    for base in node.bases:
        resolved = _resolve_test_expression(base, bindings)
        if resolved == "unittest.TestCase":
            return True
    return False


def _fixture_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef, bindings: _ImportBindings) -> bool:
    return any(
        _resolve_test_expression(_decorator_expression(decorator), bindings) in {"pytest.fixture", "fixture"}
        for decorator in node.decorator_list
    )


def _markers(decorators: list[ast.expr], bindings: _ImportBindings) -> list[str]:
    result: set[str] = set()
    for decorator in decorators:
        expression = _decorator_expression(decorator)
        resolved = _resolve_test_expression(expression, bindings)
        if resolved and ".mark." in resolved:
            result.add(resolved.rsplit(".", maxsplit=1)[-1])
    return sorted(result)


def _decorator_expression(decorator: ast.expr) -> ast.expr:
    return decorator.func if isinstance(decorator, ast.Call) else decorator


def _fixture_scope(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call):
            for keyword in decorator.keywords:
                if keyword.arg == "scope" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                    return keyword.value.value
    return "function"


def _arguments(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg:
        result.append(arguments.vararg)
    if arguments.kwarg:
        result.append(arguments.kwarg)
    return result


def _target_key(target: TestTarget) -> tuple[str, str, str, str, str]:
    return (
        target.module_name, target.function_name or "", target.class_name or "",
        target.symbol_name or "", target.file_path or "",
    )


def _test_type(file_path: str) -> TestType:
    parts = {part.lower() for part in PurePosixPath(file_path).parts[:-1]}
    if parts & {"e2e", "end_to_end"}:
        return TestType.E2E
    if parts & {"integration", "integrations"}:
        return TestType.INTEGRATION
    if "unit" in parts or "unit_tests" in parts:
        return TestType.UNIT
    return TestType.UNKNOWN


def _validate_relative_file(file_path: str) -> None:
    if not isinstance(file_path, str) or not file_path.strip() or "\\" in file_path:
        raise TestAnalysisError("file path must be a non-empty POSIX relative path")
    path = PurePosixPath(file_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in file_path.split("/")):
        raise TestAnalysisError("file path must be normalized and relative")
