"""Generate and validate an unapplied candidate patch."""
from __future__ import annotations

import json
import hashlib

from intelligence.diagnosis_engine.evidence import redact_secrets

from .errors import InvalidRepairRequestError, RepairProviderError
from .models import GeneratedPatch, PatchValidationStatus, RepairRequest, RepairResult
from .patch_parser import parse_generated_patch
from .prompt import build_repair_prompt
from .provider import RepairProvider
from .validator import validate_patch


def generate_repair(
    request: RepairRequest,
    provider: RepairProvider,
    repository_root: str,
) -> RepairResult:
    """Create a structured patch, validate it read-only, and return it unapplied."""
    if not isinstance(request, RepairRequest):
        raise InvalidRepairRequestError("request must be a RepairRequest")
    safe_request = _sanitize_request(request)
    prompt = build_repair_prompt(safe_request)
    try:
        raw = provider.generate_patch(safe_request, prompt)
    except Exception:
        raise RepairProviderError("repair provider failed") from None
    patch = parse_generated_patch(raw)
    validation = validate_patch(patch, safe_request, repository_root)
    return RepairResult(
        plan=safe_request.plan,
        generated_patch=patch,
        candidate_patch=patch if validation.status is PatchValidationStatus.VALID else None,
        validation=validation,
    )


def _sanitize_request(request: RepairRequest) -> RepairRequest:
    """Redact common credentials before a caller-supplied request reaches a provider."""
    payload = request.model_dump(mode="json")
    redacted_ids = set(payload["redacted_evidence_ids"])
    for item in payload["evidence"]:
        for key in ("summary", "content"):
            item[key], changed = redact_secrets(item[key])
            if changed:
                item["redacted"] = True
                redacted_ids.add(item["evidence_id"])
    payload["redacted_evidence_ids"] = sorted(redacted_ids)
    plan = payload["plan"]
    _redact_fields(plan, ("root_cause", "intended_change", "reason_for_change", "expected_behavior"))
    for action in plan["actions"]:
        _redact_fields(action, ("intended_change", "reason_for_change", "expected_behavior"))
        action["recommended_tests"] = [redact_secrets(value)[0] for value in action["recommended_tests"]]
    plan.pop("plan_id", None)
    plan["plan_id"] = _digest(plan)
    payload.pop("request_id", None)
    payload["request_id"] = _digest(payload)
    try:
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return RepairRequest.model_validate_json(encoded, strict=True)
    except (ValueError, TypeError) as error:
        raise InvalidRepairRequestError("repair request is invalid after safe redaction") from error


def _redact_fields(payload: dict, fields: tuple[str, ...]) -> None:
    for field in fields:
        if field in payload:
            payload[field] = redact_secrets(payload[field])[0]


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
