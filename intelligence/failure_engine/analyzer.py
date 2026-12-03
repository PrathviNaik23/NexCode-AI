"""Public deterministic failure-analysis orchestration."""
from __future__ import annotations

import re
from pathlib import Path

from intelligence.ast_engine.models import CodeIntelligence
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.execution_engine.classifier import classify_execution
from intelligence.execution_engine.models import (
    ExecutionStatus, TestCaseExecutionResult, TestExecutionResult, TestRunResult,
)
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.risk_engine.models import CodeChange
from intelligence.test_engine.models import TestAnalysis, TestCaseInfo

from .models import (
    ChangedCodeLocation, FailureAnalysis, FailureAnalysisStatus, FailureConfidence,
    FailureType, TracebackInfo,
)
from .root_cause import _normalize_relative, rank_root_causes
from .traceback_parser import parse_traceback


class FailureAnalysisError(ValueError):
    """Invalid failure-analysis input that prevents safe partial analysis."""


def analyze_failure(
    execution_result: TestRunResult | TestExecutionResult,
    *,
    repository_root: str | Path | None = None,
    test_id: str | None = None,
    test_analysis: TestAnalysis | None = None,
    dependency_graph: DependencyGraph | None = None,
    impact_analysis: ImpactAnalysis | None = None,
    code_intelligence: CodeIntelligence | None = None,
    changed_code: CodeChange | None = None,
    changed_locations: list[ChangedCodeLocation] | None = None,
    traceback_text: str | None = None,
) -> FailureAnalysis:
    """Analyze one execution or failed test without executing or importing source."""
    if not isinstance(execution_result, (TestRunResult, TestExecutionResult)):
        raise FailureAnalysisError("execution_result must be a TestRunResult or TestExecutionResult")
    if test_analysis is not None and not isinstance(test_analysis, TestAnalysis):
        raise FailureAnalysisError("test_analysis must be a TestAnalysis")
    if test_id is not None and (not isinstance(test_id, str) or not test_id.strip()):
        raise FailureAnalysisError("test_id must be a non-empty string when supplied")
    root_value = repository_root or (test_analysis.repository_root if test_analysis else None)
    if not root_value:
        raise FailureAnalysisError("repository_root or test_analysis is required")
    try:
        root = Path(root_value).expanduser().resolve(strict=True)
    except (OSError, TypeError, ValueError) as error:
        raise FailureAnalysisError("repository_root must identify an existing directory") from error
    if not root.is_dir():
        raise FailureAnalysisError("repository_root must be a directory")

    if changed_locations is not None:
        try:
            supplied_locations = list(changed_locations)
        except TypeError:
            supplied_locations = []
        valid_locations = [item for item in supplied_locations if isinstance(item, ChangedCodeLocation)]
        if len(valid_locations) != len(supplied_locations):
            # Ignore malformed optional hints while preserving useful traceback analysis.
            changed_locations = valid_locations
            invalid_locations = True
        else:
            invalid_locations = False
    else:
        invalid_locations = False

    failed_case = _select_failed_case(execution_result, test_id)
    selected_id = failed_case.test_id if failed_case else test_id
    metadata = _find_test(test_analysis, selected_id) if test_analysis and selected_id else None
    raw = traceback_text
    if raw is not None and not isinstance(raw, str):
        raise FailureAnalysisError("traceback_text must be a string")
    if raw is None:
        raw = _traceback_text(execution_result, failed_case)
    parsed = parse_traceback(raw)
    if metadata is None and test_analysis is not None and selected_id is None:
        metadata = _infer_test(test_analysis, parsed, root)
    if metadata and not selected_id:
        selected_id = metadata.test_id

    limitations: list[str] = []
    if isinstance(execution_result, TestRunResult) and test_id is None:
        failed_ids = sorted(item.test_id for item in execution_result.test_results
                            if item.status in {ExecutionStatus.FAILED, ExecutionStatus.ERROR})
        if len(failed_ids) > 1:
            limitations.append("Multiple tests failed; the lexically first test ID was selected for this single-test analysis.")
    if invalid_locations:
        limitations.append("Malformed changed-code locations were ignored.")
    if dependency_graph is not None and not isinstance(dependency_graph, DependencyGraph):
        limitations.append("DependencyGraph input was invalid and was ignored.")
        dependency_graph = None
    if impact_analysis is not None and not isinstance(impact_analysis, ImpactAnalysis):
        limitations.append("ImpactAnalysis input was invalid and was ignored.")
        impact_analysis = None
    if code_intelligence is not None and not isinstance(code_intelligence, CodeIntelligence):
        limitations.append("AST CodeIntelligence input was invalid and was ignored.")
        code_intelligence = None
    if changed_code is not None and not isinstance(changed_code, CodeChange):
        limitations.append("Changed-code input was invalid and was ignored.")
        changed_code = None
    if not raw.strip() or parsed.parser_confidence is FailureConfidence.LOW:
        limitations.append("Traceback text was absent or did not contain a confidently parsed Python frame.")
    if metadata is None:
        limitations.append("Static TestAnalysis metadata was unavailable for the selected test.")
    if dependency_graph is None:
        limitations.append("DependencyGraph was not supplied; dependency candidates were not generated.")
    if impact_analysis is None:
        limitations.append("ImpactAnalysis was not supplied; impacted-module evidence was not available.")
    if code_intelligence is None:
        limitations.append("AST CodeIntelligence was not supplied; containing function/class metadata may be incomplete.")
    if changed_code is None and not changed_locations:
        limitations.append("No changed-code information was supplied.")
    if not parsed.frames:
        limitations.append("No traceback locations were available to rank directly.")

    try:
        candidates = rank_root_causes(
            parsed, repository_root=root, test_case=metadata,
            dependency_graph=dependency_graph, impact_analysis=impact_analysis,
            code_intelligence=code_intelligence, changed_code=changed_code,
            changed_locations=changed_locations or (),
        )
    except (OSError, ValueError, TypeError) as error:
        candidates = []
        limitations.append(f"Some static evidence could not be processed: {type(error).__name__}.")
    if any(candidate.line_number is not None and not any(
        item.evidence_type.value == "source_context" for item in candidate.evidence
    ) for candidate in candidates):
        limitations.append("Bounded source context was unavailable for one or more candidate locations.")

    failure_type = _classify_failure(execution_result, parsed, root, metadata, raw)
    primary = candidates[0] if candidates and failure_type is FailureType.APPLICATION_FAILURE else None
    if failure_type is FailureType.TEST_FAILURE:
        status, confidence = FailureAnalysisStatus.TEST_FAILURE, FailureConfidence.MEDIUM
        explanation = "The available traceback points to test code or an assertion without a repository application frame."
    elif failure_type is FailureType.DEPENDENCY_FAILURE:
        status, confidence = FailureAnalysisStatus.DEPENDENCY_FAILURE, FailureConfidence.MEDIUM
        explanation = "The failure text indicates an unavailable or unresolved dependency; no application root cause is asserted."
    elif failure_type is FailureType.ENVIRONMENT_FAILURE:
        status, confidence = FailureAnalysisStatus.ENVIRONMENT_FAILURE, FailureConfidence.MEDIUM
        explanation = "The process or import failure is consistent with an execution-environment problem."
    elif failure_type is FailureType.TIMEOUT_FAILURE:
        status, confidence = FailureAnalysisStatus.TIMEOUT_FAILURE, FailureConfidence.HIGH
        explanation = "The execution timed out; this result does not identify the underlying cause of the timeout."
    elif failure_type is FailureType.COLLECTION_FAILURE:
        status, confidence = FailureAnalysisStatus.COLLECTION_FAILURE, FailureConfidence.MEDIUM
        explanation = "Test collection failed before a test-level application failure could be established."
    elif failure_type is FailureType.APPLICATION_FAILURE:
        if primary and primary.score >= 60 and (len(candidates) == 1 or primary.score - candidates[1].score >= 15):
            status = FailureAnalysisStatus.LIKELY_ROOT_CAUSE
        elif primary and primary.score >= 30:
            status = FailureAnalysisStatus.POSSIBLE_ROOT_CAUSE
        else:
            status = FailureAnalysisStatus.INSUFFICIENT_EVIDENCE
            primary = None
        confidence = primary.confidence if primary else FailureConfidence.LOW
        explanation = "Application frames were found; candidate scores rank evidence but do not prove causality."
    else:
        status, confidence = FailureAnalysisStatus.UNKNOWN_FAILURE, FailureConfidence.LOW
        explanation = "Available execution and traceback evidence is insufficient to classify the failure source."
    return FailureAnalysis(
        status=status, failure_type=failure_type, test_id=selected_id,
        traceback=parsed, candidates=candidates, primary_candidate=primary,
        confidence=confidence, explanation=explanation,
        limitations=sorted(set(limitations)),
    )


# Public alias emphasizing test-level use while preserving the full typed API.
analyze_test_failure = analyze_failure


def _select_failed_case(result: TestRunResult | TestExecutionResult,
                        test_id: str | None) -> TestCaseExecutionResult | None:
    if not isinstance(result, TestRunResult):
        return None
    failed = [item for item in result.test_results if item.status in {ExecutionStatus.FAILED, ExecutionStatus.ERROR}]
    if test_id:
        matches = [item for item in failed if _test_id_matches(item.test_id, test_id)]
        if not matches:
            raise FailureAnalysisError("test_id does not identify a failed test in the execution result")
        return sorted(matches, key=lambda item: item.test_id)[0]
    return sorted(failed, key=lambda item: item.test_id)[0] if failed else None


def _test_id_matches(left: str, right: str) -> bool:
    normalize = lambda value: re.sub(r"@L\d+$", "", value.removeprefix("./"))
    return normalize(left) == normalize(right)


def _find_test(analysis: TestAnalysis | None, test_id: str | None) -> TestCaseInfo | None:
    if analysis is None or test_id is None:
        return None
    return next((item for item in analysis.tests if _test_id_matches(item.test_id, test_id)), None)


def _infer_test(analysis: TestAnalysis, traceback: TracebackInfo, root: Path) -> TestCaseInfo | None:
    matches: list[TestCaseInfo] = []
    for test in analysis.tests:
        test_path = _normalize_relative(test.file_path, root)
        if test_path is None:
            continue
        for frame in traceback.frames:
            frame_path = _normalize_relative(frame.file_path, root)
            test_function = test.test_name.split(".")[-1]
            if frame_path == test_path and (frame.function_name is None or frame.function_name == test_function or frame.function_name.endswith(f".{test_function}")):
                matches.append(test)
                break
    return matches[0] if len(matches) == 1 else None


def _traceback_text(result: TestRunResult | TestExecutionResult,
                    failed_case: TestCaseExecutionResult | None) -> str:
    if failed_case:
        sections = [item for item in (failed_case.traceback, failed_case.failure_message) if item]
        if sections:
            return "\n".join(sections)
    return "\n".join(item for item in (result.stdout, result.stderr) if item)


def _classify_failure(result: TestRunResult | TestExecutionResult,
                      traceback: TracebackInfo, root: Path,
                      test_case: TestCaseInfo | None, raw: str) -> FailureType:
    if result.timed_out or result.status is ExecutionStatus.TIMEOUT:
        return FailureType.TIMEOUT_FAILURE
    text = (raw + "\n" + getattr(result, "stdout", "") + "\n" + getattr(result, "stderr", "")).lower()
    if "error collecting" in text or "collection error" in text or "_failedtest" in text:
        return FailureType.COLLECTION_FAILURE
    if traceback.exception_type in {"ModuleNotFoundError", "ImportError"} or "no module named" in text:
        return FailureType.DEPENDENCY_FAILURE if "no module named" in text or traceback.exception_type == "ModuleNotFoundError" else FailureType.ENVIRONMENT_FAILURE
    process_category = None
    if isinstance(result, TestRunResult):
        process_category = classify_execution(result)
        if process_category and process_category.value in {"process_error", "environment_error"}:
            return FailureType.ENVIRONMENT_FAILURE
    app_frames = [frame for frame in traceback.frames
                  if (path := _normalize_relative(frame.file_path, root)) is not None
                  and not _is_test_file(path, test_case)]
    test_frames = [frame for frame in traceback.frames
                   if (path := _normalize_relative(frame.file_path, root)) is not None
                   and _is_test_file(path, test_case)]
    if app_frames:
        return FailureType.APPLICATION_FAILURE
    if traceback.exception_type == "AssertionError" or test_frames:
        return FailureType.TEST_FAILURE
    if process_category is not None and process_category.value == "assertion_failure" and not app_frames:
        return FailureType.TEST_FAILURE
    if result.status is ExecutionStatus.ERROR:
        return FailureType.ENVIRONMENT_FAILURE
    return FailureType.UNKNOWN_FAILURE


def _is_test_file(path: str, test_case: TestCaseInfo | None) -> bool:
    if test_case and path == test_case.file_path.replace("\\", "/"):
        return True
    parts = Path(path).parts
    return bool(any(part in {"tests", "test"} for part in parts) or Path(path).name.startswith("test_") or Path(path).name.endswith("_test.py"))
