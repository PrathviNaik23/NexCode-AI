"""Bounded, deterministic conversion of pipeline reports to diagnosis evidence."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from pathlib import PureWindowsPath
from typing import Any

from intelligence.orchestrator.models import PipelineReport, StageStatus

from .errors import EmptyEvidenceError, InvalidDiagnosisRequestError
from .models import (
    DiagnosisEvidence, DiagnosisLimits, DiagnosisMetadata, DiagnosisRequest, EvidenceSource,
)

_SECRET_PATTERNS = (
    re.compile(r'''(?i)((?:[A-Za-z0-9_.-]*)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|secret|client[_-]?secret)\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;]+)'''),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:/@\s]+:[^@\s]+@"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.S),
)


def redact_secrets(value: str) -> tuple[str, bool]:
    """Replace obvious inline credentials without returning the original value."""
    redacted = value
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith("(?i)((?:"):
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        elif pattern.pattern.startswith("(?i)\\b(bearer"):
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        elif "PRIVATE KEY" in pattern.pattern:
            redacted = pattern.sub("[REDACTED PRIVATE KEY]", redacted)
        elif "AKIA" in pattern.pattern:
            redacted = pattern.sub("[REDACTED ACCESS KEY]", redacted)
        elif "gh[pousr]" in pattern.pattern:
            redacted = pattern.sub("[REDACTED TOKEN]", redacted)
        elif "postgres" in pattern.pattern:
            redacted = pattern.sub("[REDACTED DATABASE URL]", redacted)
        elif "BEGIN" in pattern.pattern:
            redacted = pattern.sub("[REDACTED PRIVATE KEY]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted, redacted != value


def is_secret_field(name: object) -> bool:
    return isinstance(name, str) and bool(re.search(
        r"(?i)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|secret|credential)", name,
    ))


def build_diagnosis_request(
    report: PipelineReport,
    *,
    limits: DiagnosisLimits | None = None,
    task: str = "Diagnose the engineering issue from the supplied evidence.",
) -> DiagnosisRequest:
    """Build bounded evidence from already-produced PipelineReport stage outputs."""
    if not isinstance(report, PipelineReport):
        raise InvalidDiagnosisRequestError("report must be a PipelineReport")
    limits = limits or DiagnosisLimits()
    candidates: list[tuple[EvidenceSource, str, Any, str | None, int | None, str | None]] = []

    def add(source: EvidenceSource, summary: str, value: Any, path=None, line=None, symbol=None) -> None:
        candidates.append((source, summary, value, path, line, symbol))

    if report.repository:
        add(EvidenceSource.REPOSITORY_METADATA, "Repository summary", {
            "project_name": report.repository.project_name,
            "total_files": report.repository.total_files,
            "languages": report.repository.languages,
        })
    add(EvidenceSource.PIPELINE_STATUS, "Pipeline status", {
        "status": report.status.value,
        "errors": [item.model_dump(mode="json") for item in report.errors],
        "warnings": [item.model_dump(mode="json") for item in report.warnings],
    })
    for stage in report.stages:
        if stage.status is not StageStatus.COMPLETED or stage.output is None:
            continue
        output = stage.output
        if stage.stage.value == "ast_analysis" and isinstance(output, dict):
            for module in _mapping_list(output.get("modules")):
                path = _string(module.get("relative_file_path"))
                symbol_names = [item.get("name") for item in (*_mapping_list(module.get("functions")), *_mapping_list(module.get("classes")))]
                selected = {key: module.get(key) for key in ("module_name", "imports", "dependency_references", "call_references", "syntax_error") if key in module}
                selected["symbols"] = [name for name in symbol_names if isinstance(name, str)]
                add(EvidenceSource.AST_FUNCTION, "AST module structure", selected, path=path)
        elif stage.stage.value == "dependency_analysis" and isinstance(output, dict):
            for edge in _mapping_list(output.get("graph", {}).get("edges") if isinstance(output.get("graph"), dict) else None):
                add(EvidenceSource.DEPENDENCY_EDGE, "Dependency graph edge", edge)
            for dependency in _mapping_list(output.get("analysis", {}).get("dependencies") if isinstance(output.get("analysis"), dict) else None):
                add(EvidenceSource.DEPENDENCY_EDGE, "Dependency analysis record", dependency)
        elif stage.stage.value == "impact_analysis":
            add(EvidenceSource.IMPACT_RESULT, "Impact analysis", output)
        elif stage.stage.value == "risk_analysis":
            factors = output.get("risk_summary", {}).get("factors", []) if isinstance(output, dict) and isinstance(output.get("risk_summary"), dict) else []
            for factor in _mapping_list(factors):
                add(EvidenceSource.RISK_FACTOR, "Risk factor", factor)
            if isinstance(output, dict):
                summary = {key: output.get(key) for key in ("changed_module", "changed_file", "total_impacted_modules", "maximum_impact_distance", "risk_summary") if key in output}
                add(EvidenceSource.RISK_FACTOR, "Risk summary", summary)
        elif stage.stage.value == "bug_analysis" and isinstance(output, dict):
            for finding in _mapping_list(output.get("findings")):
                add(EvidenceSource.BUG_FINDING, "Static bug finding", finding,
                    finding.get("relative_file_path"), finding.get("line_number"), finding.get("symbol_name"))
        elif stage.stage.value == "security_analysis" and isinstance(output, dict):
            for finding in _mapping_list(output.get("findings")):
                add(EvidenceSource.SECURITY_FINDING, "Static security finding", finding,
                    finding.get("relative_file_path"), finding.get("line_number"), finding.get("symbol_name"))
        elif stage.stage.value == "test_intelligence" and isinstance(output, dict):
            for test in _mapping_list(output.get("relevant_tests")):
                add(EvidenceSource.RELEVANT_TEST, "Relevant test", test, test.get("file_path"), test.get("line_number"), test.get("test_name"))
            for gap in _mapping_list(output.get("coverage_gaps")):
                add(EvidenceSource.TEST_GAP, "Test coverage gap", gap, gap.get("file_path"), gap.get("line_number"), gap.get("symbol_name"))
        elif stage.stage.value == "test_execution" and isinstance(output, dict):
            safe_execution = {key: output.get(key) for key in ("status", "summary", "test_results", "exit_code", "timed_out", "stdout_truncated", "stderr_truncated", "selected_test_count") if key in output}
            add(EvidenceSource.TEST_RESULT, "Test execution outcome", safe_execution)
        elif stage.stage.value == "failure_analysis":
            analyses = output if isinstance(output, list) else output.get("analyses", []) if isinstance(output, dict) else []
            for analysis in _mapping_list(analyses):
                classification = {key: analysis.get(key) for key in ("status", "failure_type", "test_id", "confidence", "explanation", "limitations") if key in analysis}
                add(EvidenceSource.FAILURE_CLASSIFICATION, "Failure classification", classification)
                traceback = analysis.get("traceback")
                if isinstance(traceback, dict):
                    for frame in _mapping_list(traceback.get("frames")):
                        frame_value, frame_path = _safe_location(frame, report)
                        add(EvidenceSource.TRACEBACK_FRAME, "Traceback frame", frame_value,
                            frame_path, frame.get("line_number"), frame.get("function_name"))
                for candidate in _mapping_list(analysis.get("candidates")):
                    candidate_value, candidate_path = _safe_location(candidate, report)
                    add(EvidenceSource.ROOT_CAUSE_CANDIDATE, "Deterministic root cause candidate", candidate_value,
                        candidate_path, candidate.get("line_number"), candidate.get("function_name"))

    if not candidates:
        raise EmptyEvidenceError("PipelineReport contains no completed deterministic evidence")
    candidates.sort(key=lambda row: (row[0].value, row[3] or "", row[4] or 0, row[5] or "", row[1], _canonical(row[2])))
    source_count = len(candidates)
    prepared: list[DiagnosisEvidence] = []
    truncated_ids: list[str] = []
    redacted_ids: list[str] = []
    omitted = max(0, source_count - limits.max_evidence_items)
    remaining_chars = limits.max_total_evidence_chars
    for index, (source, summary, value, path, line, symbol) in enumerate(candidates[:limits.max_evidence_items], 1):
        evidence_id = f"E{index:04d}"
        raw_content = _canonical(value)
        content, was_redacted = redact_secrets(_canonical(_redact_value(value)))
        was_redacted = was_redacted or content != raw_content
        summary, summary_redacted = redact_secrets(summary)
        if remaining_chars <= 0:
            omitted += 1
            continue
        item_budget = min(limits.max_chars_per_item, remaining_chars)
        safe_summary = summary[:item_budget]
        content_budget = max(0, item_budget - len(safe_summary))
        context_limit = (limits.max_traceback_context_chars if source is EvidenceSource.TRACEBACK_FRAME
                         else limits.max_source_context_chars if source is EvidenceSource.ROOT_CAUSE_CANDIDATE
                         else limits.max_chars_per_item)
        content_budget = min(content_budget, context_limit)
        truncated = len(content) > content_budget or len(summary) > item_budget
        content = content[:content_budget]
        summary = safe_summary
        consumed = len(summary) + len(content)
        remaining_chars -= consumed
        if truncated:
            truncated_ids.append(evidence_id)
        if was_redacted or summary_redacted:
            redacted_ids.append(evidence_id)
        prepared.append(DiagnosisEvidence(
            evidence_id=evidence_id, source=source, summary=summary,
            content=content, file_path=path if isinstance(path, str) else None,
            line_number=line if isinstance(line, int) and line > 0 else None,
            symbol_name=symbol if isinstance(symbol, str) else None,
            truncated=truncated, redacted=was_redacted or summary_redacted,
        ))
    while prepared and len(_canonical([item.model_dump(mode="json") for item in prepared])) > limits.max_total_evidence_chars:
        last = prepared[-1]
        overflow = len(_canonical([item.model_dump(mode="json") for item in prepared])) - limits.max_total_evidence_chars
        if last.content:
            keep = max(0, len(last.content) - max(1, overflow))
            prepared[-1] = last.model_copy(update={"content": last.content[:keep], "truncated": True})
            if last.evidence_id not in truncated_ids:
                truncated_ids.append(last.evidence_id)
        else:
            prepared.pop()
            omitted += 1
    if not prepared:
        raise EmptyEvidenceError("all deterministic evidence exceeded the configured evidence budget")
    included_ids = {item.evidence_id for item in prepared}
    metadata = DiagnosisMetadata(
        evidence_count=len(prepared), source_item_count=source_count, omitted_item_count=omitted,
        truncated_evidence_ids=sorted(included_ids & set(truncated_ids)),
        redacted_evidence_ids=sorted(included_ids & set(redacted_ids)),
        evidence_truncated=bool(omitted or included_ids & set(truncated_ids)),
    )
    if not isinstance(task, str):
        raise InvalidDiagnosisRequestError("task must be a string")
    safe_task, _ = redact_secrets(task)
    return DiagnosisRequest(task=safe_task, evidence=prepared, metadata=metadata)


def _mapping_list(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _safe_location(value: Mapping[str, Any], report: PipelineReport) -> tuple[dict[str, Any], str | None]:
    """Make traceback paths repository-relative and omit external absolute paths."""
    copied = dict(value)
    path = copied.get("file_path")
    if not isinstance(path, str):
        return copied, None
    try:
        root = Path(report.repository.project_path).expanduser().resolve() if report.repository else None
    except (OSError, RuntimeError, ValueError):
        root = None
    candidate = Path(path)
    if candidate.is_absolute() or PureWindowsPath(path).is_absolute():
        try:
            if root is None:
                raise ValueError
            path = candidate.resolve().relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):
            copied["file_path"] = "[external path omitted]"
            return copied, None
    if path.startswith("../") or path == "..":
        copied["file_path"] = "[external path omitted]"
        return copied, None
    copied["file_path"] = path.replace("\\", "/")
    return copied, copied["file_path"]


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError) as error:
        raise InvalidDiagnosisRequestError("pipeline evidence could not be serialized") from error


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)[0]
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: "[REDACTED]" if is_secret_field(key) else _redact_value(item)
                for key, item in value.items()}
    return value
