"""Strict parsing and evidence-reference validation for provider output."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from .errors import (
    DiagnosisSchemaError, InvalidEvidenceReferenceError, MalformedDiagnosisOutputError,
)
from .evidence import is_secret_field, redact_secrets
from .models import DiagnosisEvidence, DiagnosisResult

MAX_PROVIDER_OUTPUT_CHARS = 50000


def parse_diagnosis_output(raw: str | Mapping[str, Any] | DiagnosisResult) -> DiagnosisResult:
    """Parse output into strict models and redact secret-like values first."""
    if isinstance(raw, DiagnosisResult):
        payload: Any = _redact_values(raw.model_dump(mode="json"))
    elif isinstance(raw, str):
        if not raw.strip():
            raise MalformedDiagnosisOutputError("provider returned empty diagnosis output")
        if len(raw) > MAX_PROVIDER_OUTPUT_CHARS:
            raise MalformedDiagnosisOutputError("provider output exceeds the configured response size limit")
        try:
            payload = _redact_values(json.loads(raw))
        except (json.JSONDecodeError, ValueError) as error:
            raise MalformedDiagnosisOutputError("provider output is not valid JSON") from error
    elif isinstance(raw, Mapping):
        if len(json.dumps(raw, ensure_ascii=True, default=str)) > MAX_PROVIDER_OUTPUT_CHARS:
            raise MalformedDiagnosisOutputError("provider output exceeds the configured response size limit")
        payload = _redact_values(dict(raw))
    else:
        raise MalformedDiagnosisOutputError("provider returned a missing or unsupported diagnosis output")
    try:
        # JSON validation permits JSON enum strings while keeping strict scalar rules.
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        result = DiagnosisResult.model_validate_json(encoded, strict=True)
    except ValidationError as error:
        raise DiagnosisSchemaError("provider output does not match the diagnosis schema") from error
    _reject_code_output(result)
    return result


def validate_evidence_references(result: DiagnosisResult, evidence: list[DiagnosisEvidence]) -> None:
    """Reject unknown citations and locations not present in cited evidence."""
    by_id = {item.evidence_id: item for item in evidence}
    references = []
    text_checks: list[tuple[str, list[str]]] = []
    if result.root_cause:
        references.extend(result.root_cause.evidence_references)
        text_checks.append((result.root_cause.statement, [r.evidence_id for r in result.root_cause.evidence_references]))
    for finding in result.findings:
        references.extend(finding.evidence_references)
        text_checks.append((finding.statement, [r.evidence_id for r in finding.evidence_references]))
        _validate_locations(finding.locations, finding.evidence_references, by_id)
    references.extend(result.repair_strategy.evidence_references)
    text_checks.append((result.repair_strategy.recommendation,
                        [r.evidence_id for r in result.repair_strategy.evidence_references]))
    for strategy in result.test_strategy:
        references.extend(strategy.evidence_references)
        text_checks.extend((text, [r.evidence_id for r in strategy.evidence_references])
                           for text in (strategy.scenario, strategy.expected_behavior))
    unknown = sorted({reference.evidence_id for reference in references if reference.evidence_id not in by_id})
    if unknown:
        raise InvalidEvidenceReferenceError("diagnosis contains an unknown evidence reference")
    _validate_locations(result.root_cause.affected_locations, result.root_cause.evidence_references, by_id)
    for text, ids in text_checks:
        _validate_text_paths(text, ids, by_id)
    for reference in references:
        _validate_text_paths(reference.rationale, [reference.evidence_id], by_id)
    all_text = [text for text, _ in text_checks]
    all_text.extend(reference.rationale for reference in references)
    all_text.extend(result.limitations)
    if any(re.search(r"(?i)\b(?:fix|change|patch|implementation)\s+(?:was\s+)?(?:applied|made|implemented)\b|\b(?:i|we)\s+(?:fixed|changed|implemented)\b", text)
           for text in all_text):
        raise DiagnosisSchemaError("provider output claims a code change was applied")
    pass_claim = re.compile(
        r"(?i)\b(?:all\s+)?(?:tests?|test suite|suite)\s+(?:have\s+)?(?:pass(?:ed)?|succeed(?:ed)?|(?:is|are)\s+green)\b"
    )
    for text, ids in text_checks:
        if pass_claim.search(text) and not _has_passing_execution_evidence(ids, by_id):
            raise DiagnosisSchemaError("provider output claims tests passed without execution evidence")


def _validate_locations(locations, references, by_id) -> None:
    cited = {reference.evidence_id for reference in references}
    cited_locations = {
        (item.file_path, item.line_number, item.symbol_name)
        for evidence_id in cited
        if (item := by_id[evidence_id]) and item.file_path
    }
    for location in locations:
        if not any(
            path == location.file_path
            and (location.line_number is None or line == location.line_number)
            and (location.symbol_name is None or symbol == location.symbol_name)
            for path, line, symbol in cited_locations
        ):
            raise InvalidEvidenceReferenceError("diagnosis contains a location absent from its cited evidence")


_FILE_REFERENCE = re.compile(r"(?<![\w./-])((?:[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]{1,8})(?::([0-9]+))?")
_FUNCTION_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*\)")
_LINE_REFERENCE = re.compile(r"(?i)\bline\s+#?(\d+)\b")


def _validate_text_paths(text: str, evidence_ids: list[str], by_id) -> None:
    cited_locations = [by_id[item] for item in evidence_ids]
    for path, line in _FILE_REFERENCE.findall(text):
        if not any(item.file_path == path and (line == "" or item.line_number == int(line))
                   for item in cited_locations):
            raise InvalidEvidenceReferenceError("diagnosis text contains a file location absent from cited evidence")
    evidence_text = "\n".join(item.content for item in cited_locations)
    for function_name in _FUNCTION_CALL.findall(text):
        if not re.search(rf"\b{re.escape(function_name)}\b", evidence_text):
            raise InvalidEvidenceReferenceError("diagnosis text contains a function absent from cited evidence")
    available_lines = {item.line_number for item in cited_locations if item.line_number is not None}
    for line in _LINE_REFERENCE.findall(text):
        if int(line) not in available_lines:
            raise InvalidEvidenceReferenceError("diagnosis text contains a line number absent from cited evidence")


def _has_passing_execution_evidence(evidence_ids: list[str], by_id) -> bool:
    for evidence_id in evidence_ids:
        item = by_id[evidence_id]
        if item.source.value == "test_result" and re.search(
            r'"status"\s*:\s*"(?:passed|success)"', item.content, re.I,
        ):
            return True
    return False


def _redact_values(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)[0]
    if isinstance(value, list):
        return [_redact_values(item) for item in value]
    if isinstance(value, dict):
        return {key: "[REDACTED]" if is_secret_field(key) else _redact_values(item)
                for key, item in value.items()}
    return value


def _reject_code_output(result: DiagnosisResult) -> None:
    pattern = re.compile(r"(?m)^\s*(?:def|class|async\s+def|import|from)\s+|^\s*[A-Za-z_]\w*\s*=(?!=)\s*(?!\[REDACTED\])\S+")
    stack: list[Any] = [result.model_dump(mode="python")]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            if "```" in value or pattern.search(value):
                raise DiagnosisSchemaError("provider output contains executable code; code generation is outside this milestone")
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
