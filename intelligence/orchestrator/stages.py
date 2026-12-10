"""Explicit deterministic handlers for each existing intelligence engine."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel
from intelligence.code_graph.analyzer import FunctionGraphAnalyzer
from intelligence.code_graph.builder import build_function_graph

from intelligence.ast_engine.analyzer import analyze_module as analyze_ast_module
from intelligence.ast_engine.models import CodeIntelligence, ModuleInfo, SyntaxErrorInfo
from intelligence.ast_engine.parser import SourceParseError, parse_source
from intelligence.bug_engine import BugAnalysis, BugDetector, analyze_module as analyze_bug_module
from intelligence.dependency_engine import DependencyGraph, analyze_dependencies
from intelligence.failure_engine import analyze_failure
from intelligence.impact_engine import analyze_file_impact, analyze_module_impact
from intelligence.repository_scanner.scanner import scan_project
from intelligence.risk_engine import CodeChange, analyze_file_risk, analyze_module_risk
from intelligence.security_engine import SecurityAnalysis, SecurityDetector, analyze_module as analyze_security_module
from intelligence.test_engine.analyzer import analyze_test_sources
from intelligence.test_engine.models import (
    ParseIssueKind, TestAnalysis, TestFileInfo, TestParseIssue,
)
from intelligence.test_engine.project import build_project_index_from_modules, module_name_from_path
from intelligence.execution_engine import create_execution_request, run_tests
from intelligence.execution_engine.models import ExecutionStatus

from .context import PipelineContext
from .models import PipelineStage, ScannedFileInfo
from .models import RepositorySummary


class StageSkipped(Exception):
    """A valid stage was not applicable or lacked an optional input."""


@dataclass(frozen=True)
class StageOutcome:
    output: object
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)
    warnings: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StageDefinition:
    stage: PipelineStage
    requires: tuple[str, ...]
    handler: Callable[[PipelineContext], StageOutcome]
    fatal: bool = False


def _payload(value: BaseModel | dict | list) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (dict, list)):
        return value
    raise TypeError("stage output must be a Pydantic model, dict, or list")


def _execution_payload(result) -> dict[str, object]:
    """Expose stable execution outcomes without run IDs, times, or raw output."""
    return {
        "status": result.status.value,
        "summary": _payload(result.summary),
        "test_results": [
            {"test_id": item.test_id, "status": item.status.value,
             "expected": item.expected, "unexpected_pass": item.unexpected_pass}
            for item in sorted(result.test_results, key=lambda item: item.test_id)
        ],
        "exit_code": result.exit_code,
        "command": result.command,
        "working_directory": result.working_directory,
        "timed_out": result.timed_out,
        "signal": result.signal,
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
        "selected_test_count": result.selected_test_count,
    }


def _failure_payload(value) -> dict[str, object]:
    """Serialize diagnosis while omitting the untrusted raw traceback body."""
    return value.model_dump(mode="json", exclude={"traceback": {"raw_traceback"}})


def repository_scan(context: PipelineContext) -> StageOutcome:
    raw = scan_project(context.repository_root)
    repository = RepositorySummary(
        project_name=raw["project_name"], project_path=raw["project_path"],
        total_files=raw["total_files"], languages=dict(sorted(raw["languages"].items())),
    )
    files = [ScannedFileInfo(**item) for item in raw["files"]]
    context.set_repository(repository, files)
    return StageOutcome(_payload(repository), {"file_count": len(files)})


def ast_analysis(context: PipelineContext) -> StageOutcome:
    sources = context.load_python_sources()
    parsed: dict[str, ast.Module] = {}
    modules: list[ModuleInfo] = []
    issues: dict[str, TestParseIssue] = {}
    warnings: list[tuple[str, str]] = []
    for path, source in sorted(sources.items()):
        module_name = module_name_from_path(path)
        try:
            module = parse_source(source, file_path=path)
        except SourceParseError as error:
            issue_kind = ParseIssueKind.PARSE_ERROR if _is_test_path(path) else ParseIssueKind.PROJECT_PARSE_ERROR
            issue = TestParseIssue(file_path=path, kind=issue_kind,
                                   message=f"Python syntax error at line {error.line_number or 'unknown'}: {error.message}",
                                   line_number=error.line_number)
            issues[path] = issue
            modules.append(ModuleInfo(
                relative_file_path=path, module_name=module_name,
                syntax_error=SyntaxErrorInfo(message=error.message, line_number=error.line_number,
                                             column_offset=error.column_offset),
            ))
            warnings.append(("source_parse_error", f"Could not parse {path}: {error.message}"))
            continue
        parsed[path] = module
        modules.append(analyze_ast_module(module, path, module_name))
    intelligence = CodeIntelligence(repository_path=str(context.repository_root), modules=modules)
    context.set_ast(parsed, intelligence, issues)
    warnings.extend(("source_read_warning", message) for message in context.source_warnings)
    return StageOutcome(_payload(intelligence), {"parsed_files": len(parsed), "syntax_errors": len(issues)}, tuple(warnings))

def function_graph_analysis(context: PipelineContext) -> StageOutcome:
    """Build and analyze the function graph from the existing AST results."""
    if context.code_intelligence is None:
        raise StageSkipped("AST information is unavailable")

    graph = build_function_graph(context.code_intelligence)
    analyzer = FunctionGraphAnalyzer(graph)

    entry_points = analyzer.detect_entry_points()
    entry_point_details = analyzer.get_entry_point_details()

    if not graph.nodes:
        reachability_status = "not_applicable_empty_graph"
        metrics = analyzer.get_graph_metrics()
        unreachable = []
        dead_code_candidates = []
    elif not entry_points:
        reachability_status = "not_assessed_no_entry_points"
        metrics = analyzer.get_graph_metrics()
        unreachable = None
        dead_code_candidates = None
    else:
        reachability_status = "assessed"
        metrics = analyzer.get_graph_metrics(entry_points=entry_points)
        unreachable = analyzer.get_unreachable_functions(entry_points)
        dead_code_candidates = analyzer.get_dead_code_candidates(entry_points)

    analysis = {
        "nodes": [item.model_dump(mode="json") for item in graph.nodes],
        "edges": [item.model_dump(mode="json") for item in graph.edges],
        "unresolved_calls": [
            item.model_dump(mode="json") for item in graph.unresolved_calls
        ],
        "entry_points": entry_points,
        "entry_point_details": entry_point_details,
        "reachability_status": reachability_status,
        "unreachable_functions": unreachable,
        "dead_code_candidates": dead_code_candidates,
        "metrics": metrics,
        "limitations": [
            "Call resolution currently supports same-module bare-name calls.",
            "Attribute calls and cross-module function calls may remain unresolved.",
            "Dynamic dispatch, callbacks, framework routes, reflection, and external entry points may be missed.",
            "Unreachable functions and dead-code candidates are heuristic findings, not proof of dead code."
        ],
    }

    context.set_function_graph(graph, analysis)

    return StageOutcome(
        analysis,
        {
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "unresolved_calls": len(graph.unresolved_calls),
            "entry_points": len(entry_points),
        },
    )

def dependency_analysis(context: PipelineContext) -> StageOutcome:
    if context.code_intelligence is None:
        raise StageSkipped("AST information is unavailable")
    analysis = analyze_dependencies(str(context.repository_root), context.code_intelligence.modules)
    paths = {item.module_name: item.relative_file_path for item in context.code_intelligence.modules}
    graph = DependencyGraph(analysis.dependencies, module_file_paths=paths)
    context.set_dependency(analysis, graph)
    return StageOutcome({"analysis": _payload(analysis), "graph": _payload(graph.to_model())},
                        {"modules": len(paths), "edges": len(graph.edges)})


def impact_analysis(context: PipelineContext) -> StageOutcome:
    request = context.request
    if not request.changed_module and not request.changed_file:
        raise StageSkipped("No changed module or file was requested")
    if context.dependency_graph is None:
        raise StageSkipped("Dependency graph is unavailable")
    impact = (analyze_module_impact(context.dependency_graph, request.changed_module)
              if request.changed_module else analyze_file_impact(context.dependency_graph, request.changed_file))
    context.set_impact(impact)
    return StageOutcome(_payload(impact), {"impacted_modules": impact.total_count})


def risk_analysis(context: PipelineContext) -> StageOutcome:
    request = context.request
    if context.dependency_graph is None or context.impact_analysis is None:
        raise StageSkipped("Impact and dependency information are required for risk analysis")
    changed_module = request.changed_module or context.impact_analysis.changed_module
    change = CodeChange(
        changed_module=changed_module, changed_file=request.changed_file,
        changed_functions=request.changed_functions, changed_classes=request.changed_classes,
        public_api_changed=request.public_api_changed,
    )
    risk = (analyze_file_risk(context.dependency_graph, change, request.risk_config)
            if request.changed_file else analyze_module_risk(context.dependency_graph, change, request.risk_config))
    context.set_risk(risk)
    return StageOutcome(_payload(risk), {"risk_score": risk.risk_summary.risk_score})


def bug_analysis(context: PipelineContext) -> StageOutcome:
    if context.code_intelligence is None:
        raise StageSkipped("AST information is unavailable")
    detector = BugDetector()
    findings = [finding for path, module in sorted(context.ast_modules.items())
                for finding in analyze_bug_module(module, path, detector)]
    findings.sort(key=lambda item: (item.relative_file_path, item.line_number, item.column_offset, item.rule_id, item.message))
    result = BugAnalysis(repository_path=str(context.repository_root), findings=findings)
    context.set_bug(result)
    return StageOutcome(_payload(result), {"findings": len(findings)})


def security_analysis(context: PipelineContext) -> StageOutcome:
    if context.code_intelligence is None:
        raise StageSkipped("AST information is unavailable")
    detector = SecurityDetector()
    findings = [finding for path, module in sorted(context.ast_modules.items())
                for finding in analyze_security_module(module, path, detector)]
    findings.sort(key=lambda item: (item.relative_file_path, item.line_number, item.column_offset, item.rule_id, item.message))
    result = SecurityAnalysis(repository_path=str(context.repository_root), findings=findings)
    context.set_security(result)
    return StageOutcome(_payload(result), {"findings": len(findings)})


def test_intelligence(context: PipelineContext) -> StageOutcome:
    if context.code_intelligence is None or context.repository is None:
        raise StageSkipped("Repository source information is unavailable")
    test_paths = sorted(path for path in context.sources if _is_test_path(path))
    test_sources = {path: context.sources[path] for path in test_paths}
    project_modules = {path: module for path, module in context.ast_modules.items() if not _is_test_path(path)}
    project_issues = tuple(issue for path, issue in context.source_parse_issues.items() if not _is_test_path(path))
    index = build_project_index_from_modules(project_modules, parse_issues=project_issues)
    parsed_tests = {path: context.ast_modules[path] for path in test_paths if path in context.ast_modules}
    test_issues: dict[str, TestParseIssue] = {
        path: issue for path, issue in context.source_parse_issues.items() if _is_test_path(path)
    }
    discovered: list[TestFileInfo] = []
    for item in context.scanned_files:
        if item.extension != ".py" or not _is_test_path(item.path):
            continue
        issue = test_issues.get(item.path)
        if item.path not in context.sources and issue is None:
            issue = TestParseIssue(file_path=item.path, kind=ParseIssueKind.READ_ERROR,
                                   message="Test source was not available for analysis.")
            test_issues[item.path] = issue
        discovered.append(TestFileInfo(file_path=item.path, module_name=module_name_from_path(item.path),
                                       source_available=item.path in context.sources, parse_issue=issue))
    findings = []
    if context.bug_analysis:
        findings.extend(context.bug_analysis.findings)
    if context.security_analysis:
        findings.extend(context.security_analysis.findings)
    result = analyze_test_sources(
        test_sources, str(context.repository_root), project_index=index,
        parsed_test_modules=parsed_tests, preparsed_issues=test_issues,
        affected_modules=sorted(set(context.request.affected_modules) |
                                ({context.request.changed_module} if context.request.changed_module else set())),
        affected_function=context.request.affected_function,
        affected_class=context.request.affected_class,
        impact_analysis=context.impact_analysis, dependency_graph=context.dependency_graph,
        findings=findings, discovered_files=discovered,
    )
    context.set_test_analysis(result)
    return StageOutcome(_payload(result), {"discovered_tests": result.total_tests,
                                          "relevant_tests": len(result.relevant_tests),
                                          "coverage_gaps": len(result.coverage_gaps)})


def test_execution(context: PipelineContext) -> StageOutcome:
    if not context.request.execution_enabled:
        raise StageSkipped("Test execution is disabled by PipelineRequest")
    if context.test_analysis is None:
        raise StageSkipped("Test Intelligence did not produce an execution plan")
    selected = context.request.test_ids or sorted({item.test_id for item in context.test_analysis.relevant_tests})
    if not selected:
        raise StageSkipped("No tests were selected; execution was not started")
    request = create_execution_request(context.test_analysis, test_ids=selected,
                                       timeout_seconds=context.request.timeout_seconds)
    result = run_tests(request)
    context.set_execution(result)
    return StageOutcome(_execution_payload(result), {"selected_tests": len(selected), "status": result.status.value})


def failure_analysis(context: PipelineContext) -> StageOutcome:
    result = context.execution_result
    if result is None:
        raise StageSkipped("No test execution result is available")
    failed = [item for item in result.test_results if item.status in {ExecutionStatus.FAILED, ExecutionStatus.ERROR}]
    has_process_failure = result.status in {ExecutionStatus.ERROR, ExecutionStatus.FAILED, ExecutionStatus.TIMEOUT,
                                            ExecutionStatus.INCOMPLETE}
    if not failed and not has_process_failure:
        context.set_failure_analyses([])
        return StageOutcome({"analyses": [], "failure_count": 0}, {"failure_count": 0})
    analyses = []
    if failed:
        for item in sorted(failed, key=lambda value: value.test_id):
            analyses.append(analyze_failure(
                result, repository_root=context.repository_root, test_id=item.test_id,
                test_analysis=context.test_analysis, dependency_graph=context.dependency_graph,
                impact_analysis=context.impact_analysis, code_intelligence=context.code_intelligence,
                changed_code=_changed_code(context),
            ))
    else:
        analyses.append(analyze_failure(
            result, repository_root=context.repository_root, test_analysis=context.test_analysis,
            dependency_graph=context.dependency_graph, impact_analysis=context.impact_analysis,
            code_intelligence=context.code_intelligence, changed_code=_changed_code(context),
        ))
    context.set_failure_analyses(analyses)
    return StageOutcome([_failure_payload(item) for item in analyses], {"failure_count": len(analyses)})


def _changed_code(context: PipelineContext) -> CodeChange | None:
    request = context.request
    module = request.changed_module or (context.impact_analysis.changed_module if context.impact_analysis else None)
    if module is None:
        return None
    return CodeChange(changed_module=module, changed_file=request.changed_file,
                      changed_functions=request.changed_functions, changed_classes=request.changed_classes,
                      public_api_changed=request.public_api_changed)


def _is_test_path(path: str) -> bool:
    from pathlib import Path
    parts = Path(path).parts
    name = Path(path).name
    return any(part.lower() in {"test", "tests"} for part in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py")


STAGE_DEFINITIONS = (
    StageDefinition(PipelineStage.REPOSITORY_SCAN, (), repository_scan, fatal=True),
    StageDefinition(PipelineStage.AST_ANALYSIS, ("repository",), ast_analysis),
    StageDefinition(
        PipelineStage.FUNCTION_GRAPH_ANALYSIS,
        ("code_intelligence",),
        function_graph_analysis,
    ),
    StageDefinition(PipelineStage.DEPENDENCY_ANALYSIS, ("code_intelligence",), dependency_analysis),
    StageDefinition(PipelineStage.IMPACT_ANALYSIS, ("dependency_graph",), impact_analysis),
    StageDefinition(PipelineStage.RISK_ANALYSIS, ("dependency_graph", "impact_analysis"), risk_analysis),
    StageDefinition(PipelineStage.BUG_ANALYSIS, ("code_intelligence",), bug_analysis),
    StageDefinition(PipelineStage.SECURITY_ANALYSIS, ("code_intelligence",), security_analysis),
    StageDefinition(PipelineStage.TEST_INTELLIGENCE, ("code_intelligence", "repository"), test_intelligence),
    StageDefinition(PipelineStage.TEST_EXECUTION, ("test_analysis",), test_execution),
    StageDefinition(PipelineStage.FAILURE_ANALYSIS, ("execution_result",), failure_analysis),
)
