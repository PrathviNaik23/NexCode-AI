"""Transparent static test ranking for affected modules and findings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from intelligence.bug_engine.models import BugFinding
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.security_engine.models import SecurityFinding

from .collector import TestAnalysisError
from .models import (
    RelevanceScoreComponent,
    TestCaseInfo,
    TestConfidence,
    TestRelevanceInfo,
    TestRelevanceReason,
    TestTarget,
)


# Points are additive and capped at 100; repeated evidence for one reason counts once.
_REASON_POINTS = {
    TestRelevanceReason.DIRECT_TARGET: 55,
    TestRelevanceReason.IMPORTED_TARGET: 15,
    TestRelevanceReason.DEPENDENCY_TARGET: 25,
    TestRelevanceReason.IMPACTED_MODULE: 20,
    TestRelevanceReason.SAME_MODULE: 10,
    TestRelevanceReason.FINDING_LOCATION_MATCH: 40,
}
_REASON_EXPLANATIONS = {
    TestRelevanceReason.DIRECT_TARGET: "Test statically references the affected function, class, or module.",
    TestRelevanceReason.IMPORTED_TARGET: "Test imports the affected project module.",
    TestRelevanceReason.DEPENDENCY_TARGET: "Test targets a direct dependency of the affected module.",
    TestRelevanceReason.IMPACTED_MODULE: "Test targets a module listed by impact analysis.",
    TestRelevanceReason.SAME_MODULE: "Test filename/package has a matching module name.",
    TestRelevanceReason.FINDING_LOCATION_MATCH: "Test target source range or symbol matches the finding location.",
}


def find_relevant_tests(
    tests: Iterable[TestCaseInfo],
    *,
    target_modules: Iterable[str] = (),
    target_function: str | None = None,
    target_class: str | None = None,
    impact_analysis: ImpactAnalysis | None = None,
    dependency_graph: DependencyGraph | None = None,
    findings: Iterable[BugFinding | SecurityFinding] = (),
    module_file_paths: Mapping[str, str] | None = None,
) -> list[TestRelevanceInfo]:
    """Rank tests using named static signals; no semantic or runtime coverage is inferred."""
    test_list = list(tests)
    if any(not isinstance(test, TestCaseInfo) for test in test_list):
        raise TestAnalysisError("tests must contain TestCaseInfo objects")
    modules = set(target_modules)
    if any(not isinstance(module, str) or not module.strip() for module in modules):
        raise TestAnalysisError("target_modules must contain non-empty strings")
    if target_function is not None and (not isinstance(target_function, str) or not target_function.strip()):
        raise TestAnalysisError("target_function must be a non-empty string")
    if target_class is not None and (not isinstance(target_class, str) or not target_class.strip()):
        raise TestAnalysisError("target_class must be a non-empty string")
    if impact_analysis is not None and not isinstance(impact_analysis, ImpactAnalysis):
        raise TestAnalysisError("impact_analysis must be an ImpactAnalysis")
    if dependency_graph is not None and not isinstance(dependency_graph, DependencyGraph):
        raise TestAnalysisError("dependency_graph must be a DependencyGraph")

    finding_list = list(findings)
    if any(not isinstance(item, (BugFinding, SecurityFinding)) for item in finding_list):
        raise TestAnalysisError("findings must contain BugFinding or SecurityFinding objects")
    affected_modules = set(modules)
    impacted_modules: set[str] = set()
    if impact_analysis is not None:
        affected_modules.add(impact_analysis.changed_module)
        impacted_modules = {item.module_name for item in impact_analysis.all_impacted_modules}
    reverse_paths = {path: module for module, path in (module_file_paths or {}).items()}
    findings_by_path: dict[str, list[BugFinding | SecurityFinding]] = {}
    for finding in finding_list:
        module = reverse_paths.get(finding.relative_file_path) or _module_from_path(finding.relative_file_path)
        findings_by_path.setdefault(finding.relative_file_path, []).append(finding)
        affected_modules.add(module)

    direct_dependencies: set[str] = set()
    if dependency_graph is not None:
        for module in sorted(affected_modules):
            direct_dependencies.update(dependency_graph.get_dependencies(module))
    reasons_by_test: dict[str, set[TestRelevanceReason]] = {}
    matched_by_test: dict[str, dict[tuple[str, str, str, str], TestTarget]] = {}
    for test in test_list:
        test_reasons: set[TestRelevanceReason] = set()
        matched: dict[tuple[str, str, str, str], TestTarget] = {}
        target_module_set = set(test.target_modules)
        imported = set(test.imported_modules)

        if _direct_match(test.targets, affected_modules, target_function, target_class):
            test_reasons.add(TestRelevanceReason.DIRECT_TARGET)
            for target in test.targets:
                if target.module_name in affected_modules and _symbol_match(target, target_function, target_class):
                    matched[_matched_key(target)] = target
        if imported & affected_modules:
            test_reasons.add(TestRelevanceReason.IMPORTED_TARGET)
        if (target_module_set | imported) & direct_dependencies:
            test_reasons.add(TestRelevanceReason.DEPENDENCY_TARGET)
            for target in test.targets:
                if target.module_name in direct_dependencies:
                    matched[_matched_key(target)] = target
        if (target_module_set | imported) & impacted_modules:
            test_reasons.add(TestRelevanceReason.IMPACTED_MODULE)
            for target in test.targets:
                if target.module_name in impacted_modules:
                    matched[_matched_key(target)] = target
        if any(_same_module_name(test, module) for module in affected_modules):
            test_reasons.add(TestRelevanceReason.SAME_MODULE)
        relevant_findings = [
            finding
            for target in test.targets
            for finding in findings_by_path.get(target.file_path or "", ())
            if _target_matches_finding(target, finding)
        ]
        if relevant_findings:
            test_reasons.add(TestRelevanceReason.FINDING_LOCATION_MATCH)
            for target in test.targets:
                if any(
                    _target_matches_finding(target, finding)
                    for finding in findings_by_path.get(target.file_path or "", ())
                ):
                    matched[_matched_key(target)] = target
        if test_reasons:
            reasons_by_test[test.test_id] = test_reasons
            matched_by_test[test.test_id] = matched

    relevance: list[TestRelevanceInfo] = []
    for test_id, reasons in reasons_by_test.items():
        breakdown = [
            RelevanceScoreComponent(
                reason=reason,
                points=_REASON_POINTS[reason],
                explanation=_REASON_EXPLANATIONS[reason],
            )
            for reason in sorted(reasons, key=lambda item: item.value)
        ]
        relevance.append(TestRelevanceInfo(
            test_id=test_id,
            score=min(100, sum(component.points for component in breakdown)),
            reasons=sorted(reasons, key=lambda item: item.value),
            matched_targets=sorted(matched_by_test[test_id].values(), key=_matched_key),
            score_breakdown=breakdown,
        ))
    relevance.sort(key=lambda item: (-item.score, item.test_id))
    return relevance


def _direct_match(
    targets: list[TestTarget], modules: set[str], function: str | None, class_name: str | None
) -> bool:
    for target in targets:
        if target.module_name not in modules:
            continue
        if function is not None and _name_matches(target.function_name, function):
            return True
        if class_name is not None and _name_matches(target.class_name, class_name):
            return True
        if function is None and class_name is None:
            return True
    return False


def _symbol_match(target: TestTarget, function: str | None, class_name: str | None) -> bool:
    if function is None and class_name is None:
        return True
    return (
        function is not None and _name_matches(target.function_name, function)
    ) or (
        class_name is not None and _name_matches(target.class_name, class_name)
    )


def _name_matches(candidate: str | None, requested: str) -> bool:
    if candidate is None:
        return False
    return candidate == requested or candidate.rsplit(".", maxsplit=1)[-1] == requested


def _same_module_name(test: TestCaseInfo, module_name: str) -> bool:
    stem = PurePosixPath(test.file_path).stem.lower()
    for prefix in ("test_",):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    if stem.endswith("_test"):
        stem = stem[:-5]
    return stem == module_name.rsplit(".", maxsplit=1)[-1].lower()


def _target_matches_finding(target: TestTarget, finding: BugFinding | SecurityFinding) -> bool:
    if target.file_path != finding.relative_file_path:
        return False
    if finding.symbol_name and (
        _name_matches(target.function_name, finding.symbol_name)
        or _name_matches(target.class_name, finding.symbol_name)
        or _name_matches(target.symbol_name, finding.symbol_name)
    ):
        return True
    return (
        target.line_number is not None
        and target.end_line_number is not None
        and target.line_number <= finding.line_number <= target.end_line_number
    )


def _matched_key(target: TestTarget) -> tuple[str, str, str, str]:
    return (target.module_name, target.function_name or "", target.class_name or "", target.file_path or "")


def _module_from_path(file_path: str) -> str:
    path = PurePosixPath(file_path)
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)
