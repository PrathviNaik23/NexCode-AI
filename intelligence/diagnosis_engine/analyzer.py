"""Evidence-grounded AI diagnosis orchestration; no editing or execution."""
from __future__ import annotations

from .errors import EmptyEvidenceError, InvalidDiagnosisRequestError, PromptSizeExceededError, ProviderFailureError
from .evidence import is_secret_field, redact_secrets
from .models import DiagnosisEvidence, DiagnosisLimits, DiagnosisMetadata, DiagnosisRequest, DiagnosisResult
from .parser import parse_diagnosis_output, validate_evidence_references
from .prompt import build_prompt
from .provider import DiagnosisProvider


def analyze_diagnosis(request: DiagnosisRequest, provider: DiagnosisProvider) -> DiagnosisResult:
    """Build prompt, call the configured provider, parse output, and validate citations."""
    if not isinstance(request, DiagnosisRequest):
        raise InvalidDiagnosisRequestError("request must be a DiagnosisRequest")
    if not request.evidence:
        raise EmptyEvidenceError("diagnosis request contains no evidence")
    safe_request = _sanitize_request(request)
    prompt = build_prompt(safe_request)
    try:
        raw = provider.diagnose(safe_request, prompt)
    except Exception:
        raise ProviderFailureError("diagnosis provider failed") from None
    result = parse_diagnosis_output(raw)
    validate_evidence_references(result, safe_request.evidence)
    return result


def _sanitize_request(request: DiagnosisRequest) -> DiagnosisRequest:
    """Redact and enforce direct requests as well as builder-produced requests."""
    limits = DiagnosisLimits()
    if not isinstance(request.metadata, DiagnosisMetadata) or any(
        not isinstance(item, DiagnosisEvidence) for item in request.evidence
    ):
        raise InvalidDiagnosisRequestError("diagnosis request evidence or metadata is invalid")
    if len(request.evidence) > limits.max_evidence_items:
        raise PromptSizeExceededError("diagnosis request exceeds max_evidence_items")
    remaining = limits.max_total_evidence_chars
    safe_items = []
    redacted_ids = set(request.metadata.redacted_evidence_ids)
    truncated_ids = set(request.metadata.truncated_evidence_ids)
    for item in request.evidence:
        if remaining <= 0:
            raise PromptSizeExceededError("diagnosis request exceeds max_total_evidence_chars")
        safe_summary, summary_redacted = redact_secrets(item.summary)
        safe_content, content_redacted = redact_secrets(item.content)
        if item.file_path and is_secret_field(item.file_path):
            safe_path = "[REDACTED]"
            content_redacted = True
        else:
            safe_path = item.file_path
        item_budget = min(limits.max_chars_per_item, remaining)
        summary = safe_summary[:item_budget]
        context_limit = (limits.max_traceback_context_chars if item.source.value == "traceback_frame"
                         else limits.max_source_context_chars if item.source.value == "root_cause_candidate"
                         else limits.max_chars_per_item)
        content_budget = min(max(0, item_budget - len(summary)), context_limit)
        content = safe_content[:content_budget]
        truncated = item.truncated or len(safe_summary) > item_budget or len(safe_content) > content_budget
        remaining -= len(summary) + len(content)
        if summary_redacted or content_redacted:
            redacted_ids.add(item.evidence_id)
        if truncated:
            truncated_ids.add(item.evidence_id)
        safe_items.append(DiagnosisEvidence(
            evidence_id=item.evidence_id, source=item.source, summary=summary, content=content,
            file_path=safe_path, line_number=item.line_number, symbol_name=item.symbol_name,
            truncated=truncated, redacted=item.redacted or summary_redacted or content_redacted,
        ))
    task, _ = redact_secrets(request.task)
    metadata = DiagnosisMetadata(
        evidence_count=len(safe_items), source_item_count=max(request.metadata.source_item_count, len(safe_items)),
        omitted_item_count=request.metadata.omitted_item_count,
        truncated_evidence_ids=sorted(truncated_ids), redacted_evidence_ids=sorted(redacted_ids),
        evidence_truncated=bool(request.metadata.omitted_item_count or truncated_ids),
    )
    return DiagnosisRequest(task=task, evidence=safe_items, metadata=metadata)
