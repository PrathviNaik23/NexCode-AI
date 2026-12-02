"""Conservative static test-target gap analysis, not runtime code coverage."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping

from intelligence.bug_engine.models import BugFinding, BugSeverity
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.security_engine.models import SecurityFinding, SecuritySeverity

from .collector import TestAnalysisError
from .models import (
    TestCaseInfo,
    TestConfidence,
    TestCoverageGap,
    TestGapSeverity,
    TestTarget,
)
from .project import ProjectIndex, build_project_index, module_name_from_path


def analyze_test_gaps(
    project: ProjectIndex | Mapping[str, str],
    tests: Iterable[TestCaseInfo],
    *,
    affected_modules: Iterable[str] | None = None,
    affected_functions: Iterable[str] = (),
    affected_classes: Iterable[str] = (),
    findings: Iterable[BugFinding | SecurityFinding] = (),
    module_file_paths: Mapping[str, str] | None = None,
    impact_analysis: ImpactAnalysis | None = None,
) -> list[TestCoverageGap]:
    """Find missing direct test targets and plainly recognizable error scenarios.

    The findings describe static references only; they are not runtime line or
    branch coverage measurements.
    """
    index = project if isinstance(project, ProjectIndex) else build_project_index(project)
    if impact_analysis is not None and not isinstance(impact_analysis, ImpactAnalysis):
        raise TestAnalysisError("impact_analysis must be an ImpactAnalysis")
    test_list = list(tests)
    if any(not isinstance(test, TestCaseInfo) for test in test_list):
        raise TestAnalysisError("tests must contain TestCaseInfo objects")
    affected = set(affected_modules or ())
    functions = set(affected_functions)
    classes = set(affected_classes)
    if any(not isinstance(name, str) or not name.strip() for name in (*functions, *classes)):
        raise TestAnalysisError("affected function/class names must be non-empty strings")
    if impact_analysis is not None:
        affected.add(impact_analysis.changed_module)
        affected.update(item.module_name for item in impact_analysis.all_impacted_modules)
    scope = affected or set(index.modules)
    all_symbols = not functions and not classes
    gaps: dict[tuple[str, str, str, str], TestCoverageGap] = {}

    target_functions = {name for test in test_list for name in test.target_functions}
    target_classes = {name for test in test_list for name in test.target_classes}
    module_references = {
        module for test in test_list for module in (*test.target_modules, *test.imported_modules)
    }
    tests_by_function: dict[str, list[TestCaseInfo]] = {}
    for test in test_list:
        for target in test.targets:
            if target.function_name:
                tests_by_function.setdefault(target.function_name, []).append(test)

    for module_name in sorted(scope):
        module = index.modules.get(module_name)
        if module is None:
            continue
        for node in module.module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                if not all_symbols and not _selected_symbol(f"{module_name}.{node.name}", functions):
                    continue
                target = TestTarget(
                    module_name=module_name, file_path=module.file_path,
                    function_name=f"{module_name}.{node.name}",
                    confidence=TestConfidence.HIGH, line_number=node.lineno,
                    end_line_number=getattr(node, "end_lineno", None),
                )
                direct = _name_matches_in_set(target_functions, target.function_name)
                add_module_test = module_name in module_references
                if not direct:
                    reason = (
                        "Tests reference this module, but no statically identified test directly targets this function."
                        if add_module_test else "No discovered test statically references this public function."
                    )
                    _add_gap(gaps, TestCoverageGap(
                        target=target,
                        scenario=f"exercise public function {node.name}",
                        reason=reason,
                        severity=TestGapSeverity.LOW,
                        confidence=TestConfidence.LOW if add_module_test else TestConfidence.MEDIUM,
                        source_line=node.lineno,
                    ))
                _add_inferred_scenarios(
                    gaps, node, target,
                    tests_by_function.get(target.function_name or "", []),
                )
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                class_qualified = f"{module_name}.{node.name}"
                include_class = all_symbols or _selected_symbol(class_qualified, classes)
                include_methods = all_symbols or include_class or any(
                    _selected_symbol(f"{class_qualified}.{method.name}", functions)
                    for method in node.body
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
                if not include_class and not include_methods:
                    continue
                target = TestTarget(
                    module_name=module_name, file_path=module.file_path,
                    class_name=f"{module_name}.{node.name}",
                    confidence=TestConfidence.HIGH, line_number=node.lineno,
                    end_line_number=getattr(node, "end_lineno", None),
                )
                if include_class and not _name_matches_in_set(target_classes, target.class_name):
                    _add_gap(gaps, TestCoverageGap(
                        target=target,
                        scenario=f"exercise public class {node.name}",
                        reason="No statically identified test directly targets this public class.",
                        severity=TestGapSeverity.LOW,
                        confidence=TestConfidence.LOW,
                        source_line=node.lineno,
                    ))
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and not method.name.startswith("_"):
                        if not all_symbols and not _selected_symbol(
                            f"{class_qualified}.{method.name}", functions
                        ) and not include_class:
                            continue
                        method_target = TestTarget(
                            module_name=module_name,
                            file_path=module.file_path,
                            function_name=f"{module_name}.{node.name}.{method.name}",
                            class_name=f"{module_name}.{node.name}",
                            confidence=TestConfidence.HIGH,
                            line_number=method.lineno,
                            end_line_number=getattr(method, "end_lineno", None),
                        )
                        if not _name_matches_in_set(target_functions, method_target.function_name):
                            _add_gap(gaps, TestCoverageGap(
                                target=method_target,
                                scenario=f"exercise public method {node.name}.{method.name}",
                                reason="No statically identified test directly targets this public method.",
                                severity=TestGapSeverity.LOW,
                                confidence=TestConfidence.LOW,
                                source_line=method.lineno,
                            ))
                        _add_inferred_scenarios(
                            gaps, method, method_target,
                            tests_by_function.get(method_target.function_name or "", []),
                        )

    module_paths = dict(module_file_paths or {name: item.file_path for name, item in index.modules.items()})
    path_map = {path: name for name, path in module_paths.items()}
    finding_list = list(findings)
    targets_by_file: dict[str, list[TestTarget]] = {}
    for test in test_list:
        for target in test.targets:
            if target.file_path:
                targets_by_file.setdefault(target.file_path, []).append(target)
    for finding in finding_list:
        if not isinstance(finding, (BugFinding, SecurityFinding)):
            raise TestAnalysisError("findings must contain BugFinding or SecurityFinding objects")
        module_name = path_map.get(finding.relative_file_path) or module_name_from_path(finding.relative_file_path)
        target = TestTarget(
            module_name=module_name,
            file_path=finding.relative_file_path,
            symbol_name=finding.symbol_name,
            confidence=TestConfidence.MEDIUM if finding.symbol_name else TestConfidence.LOW,
            line_number=finding.line_number,
            end_line_number=finding.line_number,
        )
        candidates = targets_by_file.get(finding.relative_file_path, ())
        location_is_covered = any(
            (
                finding.symbol_name is not None
                and (
                    target.symbol_name == finding.symbol_name
                    or bool(target.function_name and target.function_name.endswith("." + finding.symbol_name))
                    or bool(target.class_name and target.class_name.endswith("." + finding.symbol_name))
                )
            )
            or (
                finding.symbol_name is None
                and target.line_number is not None
                and target.end_line_number is not None
                and target.line_number <= finding.line_number <= target.end_line_number
            )
            for target in candidates
        )
        if not location_is_covered:
            severity = _gap_severity(finding.severity)
            _add_gap(gaps, TestCoverageGap(
                target=target,
                scenario=f"exercise behavior at finding location {finding.line_number}",
                reason="No statically identified test target or source range matches this finding location.",
                severity=severity,
                confidence=TestConfidence.LOW,
                source_line=finding.line_number,
            ))

    return sorted(gaps.values(), key=_gap_sort_key)


def _add_inferred_scenarios(
    gaps: dict[tuple[str, str, str, str], TestCoverageGap],
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    target: TestTarget,
    tests: list[TestCaseInfo],
) -> None:
    directly_relevant = tests
    names = " ".join(_normalize_test_words(test.test_name) for test in directly_relevant)
    argument_names = {argument.arg for argument in _function_arguments(function.args)}
    for node in ast.walk(function):
        if isinstance(node, ast.Raise):
            exception_name = _exception_name(node.exc)
            if exception_name and _normalize_test_words(exception_name) in names:
                continue
            scenario = f"verify the {exception_name or 'exception'} error path"
            _add_gap(gaps, TestCoverageGap(
                target=target,
                scenario=scenario,
                reason=f"Function contains an explicit raise{f' of {exception_name}' if exception_name else ''}; no matching scenario name was identified.",
                severity=TestGapSeverity.MEDIUM,
                confidence=TestConfidence.LOW,
                source_line=node.lineno,
            ))
        elif isinstance(node, ast.If) and any(isinstance(statement, ast.Raise) for statement in node.body):
            guarded = _guarded_argument(node.test, argument_names)
            if guarded is None:
                continue
            scenario = f"verify validation/error behavior for {guarded}"
            if scenario.lower() in names or f"invalid {guarded}" in names or f"missing {guarded}" in names:
                continue
            _add_gap(gaps, TestCoverageGap(
                target=target,
                scenario=scenario,
                reason=f"Function raises from a guard involving parameter {guarded!r}; no matching test scenario name was identified.",
                severity=TestGapSeverity.MEDIUM,
                confidence=TestConfidence.LOW,
                source_line=node.lineno,
            ))


def _guarded_argument(test: ast.expr, argument_names: set[str]) -> str | None:
    names = [node.id for node in ast.walk(test) if isinstance(node, ast.Name) and node.id in argument_names]
    if names and (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                  or isinstance(test, ast.Compare)):
        return sorted(set(names))[0]
    return None


def _exception_name(expression: ast.expr | None) -> str | None:
    if isinstance(expression, ast.Call):
        expression = expression.func
    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        return expression.attr
    return None


def _normalize_test_words(value: str) -> str:
    import re

    camel_spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    return re.sub(r"[^a-z0-9]+", " ", camel_spaced.lower()).strip()


def _function_arguments(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg:
        result.append(arguments.vararg)
    if arguments.kwarg:
        result.append(arguments.kwarg)
    return result


def _name_matches_in_set(names: set[str], qualified: str | None) -> bool:
    if qualified is None:
        return False
    return qualified in names


def _selected_symbol(qualified: str, requested: set[str]) -> bool:
    return qualified in requested or qualified.rsplit(".", maxsplit=1)[-1] in requested


def _gap_severity(severity: BugSeverity | SecuritySeverity) -> TestGapSeverity:
    value = severity.value
    if value in {"high", "critical"}:
        return TestGapSeverity.HIGH
    if value == "medium":
        return TestGapSeverity.MEDIUM
    if value == "low":
        return TestGapSeverity.LOW
    return TestGapSeverity.INFO


def _add_gap(gaps: dict[tuple[str, str, str, str], TestCoverageGap], gap: TestCoverageGap) -> None:
    target = gap.target
    key = (target.module_name, target.function_name or target.class_name or target.symbol_name or "", gap.scenario, str(gap.source_line or 0))
    gaps.setdefault(key, gap)


def _gap_sort_key(gap: TestCoverageGap) -> tuple[str, str, int, str]:
    return (
        gap.target.module_name,
        gap.target.function_name or gap.target.class_name or gap.target.symbol_name or "",
        gap.source_line or 0,
        gap.scenario,
    )
