"""Candidate generation and bounded, explainable root-cause scoring."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from intelligence.ast_engine.models import CodeIntelligence, FunctionInfo
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.risk_engine.models import CodeChange
from intelligence.test_engine.models import TestCaseInfo

from .evidence import make_evidence
from .models import (
    ChangedCodeLocation, FailureConfidence, FailureEvidence, FailureEvidenceType,
    RootCauseCandidate, TracebackInfo,
)


def rank_root_causes(
    traceback: TracebackInfo,
    *,
    repository_root: str | Path,
    test_case: TestCaseInfo | None = None,
    dependency_graph: DependencyGraph | None = None,
    impact_analysis: ImpactAnalysis | None = None,
    code_intelligence: CodeIntelligence | None = None,
    changed_code: CodeChange | None = None,
    changed_locations: Iterable[ChangedCodeLocation] = (),
) -> list[RootCauseCandidate]:
    """Generate candidates from direct evidence and existing static metadata.

    Scores are capped sums of explicit evidence points. Traceback location (40)
    dominates supporting static evidence; scores are rankings, not probabilities.
    """
    if not isinstance(traceback, TracebackInfo):
        raise TypeError("traceback must be TracebackInfo")
    if dependency_graph is not None and not isinstance(dependency_graph, DependencyGraph):
        raise TypeError("dependency_graph must be a DependencyGraph")
    if impact_analysis is not None and not isinstance(impact_analysis, ImpactAnalysis):
        raise TypeError("impact_analysis must be an ImpactAnalysis")
    if code_intelligence is not None and not isinstance(code_intelligence, CodeIntelligence):
        raise TypeError("code_intelligence must be CodeIntelligence")
    if changed_code is not None and not isinstance(changed_code, CodeChange):
        raise TypeError("changed_code must be CodeChange")
    root = Path(repository_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("repository_root must be a directory")
    graph = dependency_graph
    code_modules = {module.module_name: module for module in code_intelligence.modules} if code_intelligence else {}
    code_by_path = {module.relative_file_path: module for module in code_intelligence.modules} if code_intelligence else {}
    graph_paths = graph.module_file_paths if graph is not None else {}
    test_path = _normalize_relative(test_case.file_path, root) if test_case else None
    candidates: dict[tuple[str, int | None, str | None, str | None], list[FailureEvidence]] = {}
    metadata: dict[tuple[str, int | None, str | None, str | None], tuple[str | None, str | None, str | None]] = {}

    def add(path: str | None, line: int | None, module: str | None,
            function: str | None, class_name: str | None, evidence: FailureEvidence) -> None:
        normalized = _normalize_relative(path, root) if path else None
        if normalized is None or normalized == ".":
            return
        key = (normalized, line, function, class_name)
        candidates.setdefault(key, []).append(evidence)
        metadata[key] = (module, function, class_name)

    for frame in traceback.frames:
        rel = _normalize_relative(frame.file_path, root)
        if rel is None:
            continue
        module = frame.module_name or _module_for_path(rel, code_by_path, graph_paths)
        function, class_name = frame.function_name, None
        ast_function, ast_class = _ast_location(code_by_path.get(rel), frame.line_number)
        function = function or ast_function
        class_name = ast_class
        if rel != test_path and not _is_test_path(rel):
            add(rel, frame.line_number, module, function, class_name, make_evidence(
                FailureEvidenceType.TRACEBACK_LOCATION,
                "Python traceback names this application source location.",
                f"{rel}:{frame.line_number}", traceback.parser_confidence,
            ))
            if traceback.exception_type:
                add(rel, frame.line_number, module, function, class_name, make_evidence(
                    FailureEvidenceType.EXCEPTION_TYPE,
                    f"The failing execution reports {traceback.exception_type}.",
                    traceback.exception_type, traceback.parser_confidence,
                ))
            if frame.code_line and not _looks_sensitive(frame.code_line):
                key = (rel, frame.line_number, function, class_name)
                candidates[key].append(make_evidence(
                    FailureEvidenceType.SOURCE_CONTEXT,
                    "The traceback includes a non-sensitive source line at this location.",
                    f"{rel}:{frame.line_number}", FailureConfidence.LOW,
                ))

    if test_case:
        for target in test_case.targets:
            path = target.file_path or graph_paths.get(target.module_name) or code_modules.get(target.module_name, None)
            if not isinstance(path, str):
                path = getattr(path, "relative_file_path", None)
            function = target.function_name
            class_name = target.class_name
            evidence_type = FailureEvidenceType.FUNCTION_REFERENCE if function else FailureEvidenceType.CLASS_REFERENCE if class_name else FailureEvidenceType.FUNCTION_REFERENCE
            add(path, target.line_number, target.module_name, function, class_name, make_evidence(
                evidence_type,
                "Static Test Intelligence links the failing test to this target.",
                test_case.test_id, FailureConfidence.MEDIUM,
            ))
        if test_path:
            test_frames = [frame for frame in traceback.frames
                           if _normalize_relative(frame.file_path, root) == test_path]
            test_line = test_frames[-1].line_number if test_frames else test_case.line_number
            test_function = test_frames[-1].function_name if test_frames else test_case.test_name
            add(test_path, test_line, test_case.module_name, test_function, None, make_evidence(
                FailureEvidenceType.FAILING_TEST,
                "This is the failing test location; it is not automatically an application root cause.",
                test_case.test_id, FailureConfidence.MEDIUM,
            ))
            if traceback.exception_type == "AssertionError":
                add(test_path, test_line, test_case.module_name, test_function, None, make_evidence(
                    FailureEvidenceType.ASSERTION_FAILURE,
                    "The failing test reports an AssertionError.",
                    test_case.test_id, FailureConfidence.MEDIUM,
                ))

        target_modules = sorted({target.module_name for target in test_case.targets})
        if graph is not None:
            direct_edges: list[tuple[str, str]] = []
            direct_modules: set[str] = set()
            for target_module in target_modules:
                for module in graph.get_dependencies(target_module):
                    direct_edges.append((target_module, module))
                    direct_modules.add(module)
            for target_module, module in sorted(set(direct_edges)):
                path = graph_paths.get(module) or getattr(code_modules.get(module), "relative_file_path", None)
                add(path, None, module, None, None, make_evidence(
                    FailureEvidenceType.DIRECT_DEPENDENCY,
                    f"{module} is a direct dependency of tested module {target_module}.",
                    f"dependency:{target_module}->{module}", FailureConfidence.MEDIUM,
                ))

            # One deterministic breadth-first walk across all tested targets.
            distances = {module: 1 for module in direct_modules}
            visited = direct_modules | set(target_modules)
            frontier = sorted(direct_modules)
            while frontier:
                next_frontier: list[str] = []
                for parent in frontier:
                    for module in graph.get_dependencies(parent):
                        if module in visited:
                            continue
                        visited.add(module)
                        distances[module] = distances[parent] + 1
                        next_frontier.append(module)
                frontier = sorted(next_frontier)
            for module in sorted(distances):
                if distances[module] == 1:
                    continue
                path = graph_paths.get(module) or getattr(code_modules.get(module), "relative_file_path", None)
                add(path, None, module, None, None, make_evidence(
                    FailureEvidenceType.TRANSITIVE_DEPENDENCY,
                    f"{module} is {distances[module]} dependency edge(s) from a tested target.",
                    f"dependency:targets->{module}", FailureConfidence.LOW,
                ))

    if impact_analysis:
        for item in impact_analysis.all_impacted_modules:
            path = item.relative_file_path or graph_paths.get(item.module_name) or getattr(code_modules.get(item.module_name), "relative_file_path", None)
            add(path, None, item.module_name, None, None, make_evidence(
                FailureEvidenceType.IMPACTED_MODULE,
                f"{item.module_name} is listed as an impacted module at distance {item.distance}.",
                f"impact:{impact_analysis.changed_module}", FailureConfidence.LOW,
            ))

    changes = list(changed_locations)
    if changed_code and changed_code.changed_file:
        changed_path = _normalize_relative(changed_code.changed_file, root)
        if changed_path:
            add(changed_path, None, changed_code.changed_module, None, None, make_evidence(
                FailureEvidenceType.CHANGED_CODE,
                "The caller identified this file as changed; this alone is weak causal evidence.",
                f"change:{changed_path}", FailureConfidence.LOW,
            ))
            for key in list(candidates):
                if key[0] == changed_path and key != (changed_path, None, None, None):
                    candidates[key].append(make_evidence(
                        FailureEvidenceType.CHANGED_CODE,
                        "The candidate is in a file identified as changed by the caller.",
                        f"change:{changed_path}", FailureConfidence.MEDIUM,
                    ))
    elif changed_code:
        changed_module = changed_code.changed_module
        changed_path = graph_paths.get(changed_module) or getattr(code_modules.get(changed_module), "relative_file_path", None)
        if changed_path:
            add(changed_path, None, changed_module, None, None, make_evidence(
                FailureEvidenceType.CHANGED_CODE,
                "The caller identified this module as changed; this alone is weak causal evidence.",
                f"change:{changed_module}", FailureConfidence.LOW,
            ))
    for change in changes:
        changed_path = _normalize_relative(change.file_path, root)
        if changed_path is None:
            continue
        matched = [key for key in candidates if key[0] == changed_path and (key[1] is None or change.start_line <= key[1] <= change.end_line)]
        if not matched:
            add(changed_path, change.start_line, None, None, None, make_evidence(
                FailureEvidenceType.CHANGED_CODE,
                "The caller identified this source range as changed; overlap alone does not establish causality.",
                f"{changed_path}:{change.start_line}-{change.end_line}", FailureConfidence.LOW,
            ))
        for key in matched:
            candidates[key].append(make_evidence(
                FailureEvidenceType.CHANGED_CODE,
                "The candidate location overlaps code identified as changed by the caller.",
                f"{changed_path}:{change.start_line}-{change.end_line}", FailureConfidence.MEDIUM,
            ))
    if changed_code:
        for module_name in sorted(set(changed_code.changed_functions) | set(changed_code.changed_classes)):
            for key in candidates:
                module, function, class_name = metadata[key]
                function_matches = function == module_name or (function is not None and function.endswith(f".{module_name}"))
                if module == changed_code.changed_module and (function_matches or class_name == module_name):
                    candidates[key].append(make_evidence(
                        FailureEvidenceType.CHANGED_CODE,
                        f"The candidate function or class {module_name} is listed as changed.",
                        f"change:{changed_code.changed_module}:{module_name}", FailureConfidence.MEDIUM,
                    ))

    output: list[RootCauseCandidate] = []
    source_cache: dict[str, list[str] | None] = {}
    for key, evidence in candidates.items():
        path, line, function, class_name = key
        module, _, _ = metadata[key]
        if line is not None:
            source_line = _safe_source_line(root, path, line, source_cache)
            if source_line:
                evidence.append(make_evidence(
                    FailureEvidenceType.SOURCE_CONTEXT,
                    "A bounded repository source line is available at the candidate location.",
                    f"{path}:{line}", FailureConfidence.LOW,
                ))
        evidence_by_key = {
            (item.evidence_type, item.source, item.description): item for item in evidence
        }
        evidence = sorted(evidence_by_key.values(), key=lambda item: (item.evidence_type.value, item.source, item.description))
        score = min(100, sum(item.weight for item in evidence))
        confidence = FailureConfidence.HIGH if score >= 55 else FailureConfidence.MEDIUM if score >= 20 else FailureConfidence.LOW
        explanation = "Score is the capped sum of the listed evidence weights; it is a ranking, not a probability."
        output.append(RootCauseCandidate(
            file_path=path, line_number=line, module_name=module, function_name=function,
            class_name=class_name, score=score, confidence=confidence, evidence=evidence,
            explanation=explanation,
        ))
    return sorted(output, key=lambda item: (-item.score, item.file_path, item.line_number or 0, item.function_name or "", item.class_name or ""))


def _normalize_relative(value: str | None, root: Path) -> str | None:
    if not value:
        return None
    path = Path(value)
    try:
        resolved = path.resolve(strict=False) if path.is_absolute() else (root / path).resolve(strict=False)
        relative = resolved.relative_to(root).as_posix()
        return None if relative == "." else relative
    except (OSError, ValueError):
        return None


def _is_test_path(path: str) -> bool:
    parts = Path(path).parts
    return bool(any(part in {"tests", "test"} for part in parts) or Path(path).name.startswith("test_") or Path(path).name.endswith("_test.py"))


def _module_for_path(path: str, code_by_path: dict, graph_paths: dict[str, str]) -> str | None:
    for name, candidate in graph_paths.items():
        if candidate == path:
            return name
    module = code_by_path.get(path)
    return module.module_name if module else None


def _ast_location(module, line: int) -> tuple[str | None, str | None]:
    if module is None:
        return None, None
    found_function: str | None = None
    found_class: str | None = None

    def functions(items: list[FunctionInfo], prefix: str = "") -> None:
        nonlocal found_function
        for item in items:
            end = item.end_line_number or item.line_number
            if item.line_number <= line <= end:
                found_function = f"{prefix}.{item.name}" if prefix else item.name
                functions(item.nested_functions, found_function)

    def classes(items) -> None:
        nonlocal found_class
        for item in items:
            end = item.end_line_number or item.line_number
            if item.line_number <= line <= end:
                found_class = item.name
                functions(item.methods, item.name)
                classes(item.nested_classes)

    functions(module.functions)
    classes(module.classes)
    return found_function, found_class


_SECRET = re.compile(r"(?i)(password|passwd|secret|token|api[_-]?key|credential|private[_-]?key)\s*[:=]")
_SECRET_VALUE = re.compile(r"(?i)(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def _looks_sensitive(line: str) -> bool:
    return bool(_SECRET.search(line) or _SECRET_VALUE.search(line))


def _safe_source_line(root: Path, relative_path: str, line_number: int,
                      cache: dict[str, list[str] | None]) -> str | None:
    if relative_path not in cache:
        if len(cache) >= 20:
            return None
        try:
            path = (root / relative_path).resolve(strict=True)
        except OSError:
            cache[relative_path] = None
            return None
        try:
            path.relative_to(root)
        except ValueError:
            cache[relative_path] = None
            return None
        try:
            if not path.is_file() or path.stat().st_size > 2_000_000:
                cache[relative_path] = None
                return None
            cache[relative_path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            cache[relative_path] = None
    lines = cache[relative_path]
    if lines is None or line_number > len(lines):
        return None
    text = lines[line_number - 1].strip()
    if not text:
        return None
    # Record that context exists without returning source text that could contain
    # an unrecognized credential or other sensitive literal.
    return "[source line available; content omitted for secret safety]"
