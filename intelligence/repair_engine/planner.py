"""Convert validated AI diagnosis and pipeline evidence into a repair plan."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from intelligence.diagnosis_engine.models import (
    DiagnosisRequest, DiagnosisResult, EvidenceSource,
)
from intelligence.diagnosis_engine.parser import validate_evidence_references
from intelligence.diagnosis_engine.evidence import redact_secrets
from intelligence.orchestrator.models import PipelineReport, PipelineStage, StageStatus

from .errors import InvalidRepairRequestError, RepairPlanningError
from .models import (
    RepairAction, RepairActionType, RepairConfidence, RepairEvidence, RepairLocation,
    RepairPlan, RepairRequest, validate_relative_path,
)

MAX_REPAIR_EVIDENCE_CHARS = 12000
MAX_REPAIR_EVIDENCE_ITEM_CHARS = 1200


def create_repair_plan(
    diagnosis: DiagnosisResult,
    diagnosis_request: DiagnosisRequest,
    report: PipelineReport,
) -> RepairPlan:
    """Validate diagnosis citations and make one explicit action per affected file."""
    if not isinstance(diagnosis, DiagnosisResult):
        raise RepairPlanningError("diagnosis must be a validated DiagnosisResult")
    if not isinstance(diagnosis_request, DiagnosisRequest):
        raise RepairPlanningError("diagnosis_request must be a DiagnosisRequest")
    if not isinstance(report, PipelineReport):
        raise RepairPlanningError("report must be a PipelineReport")
    try:
        diagnosis = DiagnosisResult.model_validate_json(diagnosis.model_dump_json(), strict=True)
        diagnosis_request = DiagnosisRequest.model_validate_json(diagnosis_request.model_dump_json(), strict=True)
        report = PipelineReport.model_validate_json(report.model_dump_json(), strict=True)
    except (ValidationError, ValueError, TypeError):
        raise RepairPlanningError("diagnosis or pipeline evidence failed model revalidation") from None
    try:
        validate_evidence_references(diagnosis, diagnosis_request.evidence)
    except ValueError as error:
        raise RepairPlanningError("diagnosis evidence references could not be validated") from error

    repository_files = _repository_files(report)
    repository_fingerprint = _repository_fingerprint(report.repository.project_path if report.repository else None)
    report_root_fingerprint = _repository_fingerprint(report.repository_root)
    if repository_fingerprint != report_root_fingerprint:
        raise RepairPlanningError("repository summary does not match PipelineReport root")
    evidence_by_id = {item.evidence_id: item for item in diagnosis_request.evidence}
    references = _diagnosis_references(diagnosis)
    if not references:
        raise RepairPlanningError("diagnosis has no evidence references")
    location_rows: dict[tuple[str, int | None, str | None], set[str]] = defaultdict(set)
    for location in (*diagnosis.root_cause.affected_locations,
                     *(location for finding in diagnosis.findings for location in finding.locations)):
        key = (location.file_path, location.line_number, location.symbol_name)
        location_rows[key].update(ref.evidence_id for ref in diagnosis.root_cause.evidence_references
                                  if evidence_by_id[ref.evidence_id].file_path == location.file_path)
        for finding in diagnosis.findings:
            if location in finding.locations:
                location_rows[key].update(ref.evidence_id for ref in finding.evidence_references
                                          if evidence_by_id[ref.evidence_id].file_path == location.file_path)
    location_reference_ids = {
        ref.evidence_id for ref in diagnosis.root_cause.evidence_references
    }
    location_reference_ids.update(ref.evidence_id for ref in diagnosis.repair_strategy.evidence_references)
    for finding in diagnosis.findings:
        location_reference_ids.update(ref.evidence_id for ref in finding.evidence_references)
    for reference in sorted(location_reference_ids):
        item = evidence_by_id[reference]
        if item.file_path and item.source not in {
            EvidenceSource.RELEVANT_TEST, EvidenceSource.TEST_GAP, EvidenceSource.TEST_RESULT,
        }:
            location_rows[(item.file_path, item.line_number, item.symbol_name)].add(reference)
    for (path, _, _), ids in location_rows.items():
        if path not in repository_files:
            raise RepairPlanningError(f"diagnosis location is not a scanned repository file: {path}")
        if not ids:
            # Root-cause locations are already reference-validated; associate them with all root references.
            ids.update(ref.evidence_id for ref in diagnosis.root_cause.evidence_references)
    if not location_rows:
        raise RepairPlanningError("diagnosis does not identify any evidence-backed affected file")

    locations = sorted(
        (RepairLocation(file_path=path, line_number=line, symbol_name=symbol)
         for path, line, symbol in location_rows),
        key=lambda item: (item.file_path, item.line_number or 0, item.symbol_name or ""),
    )
    files = sorted({item.file_path for item in locations})
    reference_ids = sorted(set(references))
    if len(reference_ids) > 64 or len(files) > 64:
        raise RepairPlanningError("diagnosis exceeds repair planning limits")
    tests = sorted({item.scenario for item in diagnosis.test_strategy})
    expected = sorted({item.expected_behavior for item in diagnosis.test_strategy})
    if not tests or not expected:
        raise RepairPlanningError("diagnosis must include a test strategy and expected behavior")
    confidence = RepairConfidence(diagnosis.root_cause.confidence.value)
    reason = diagnosis.root_cause.statement
    intended = diagnosis.repair_strategy.recommendation
    if len(intended) > 1600 or len("; ".join(expected)) > 1600:
        raise RepairPlanningError("diagnosis repair strategy exceeds plan text limits")
    actions = []
    for index, path in enumerate(files, 1):
        file_locations = [item for item in locations if item.file_path == path]
        file_refs = sorted({evidence_id for item in file_locations
                            for evidence_id in location_rows[(item.file_path, item.line_number, item.symbol_name)]})
        actions.append(RepairAction(
            action_id=f"A{index:03d}", action_type=RepairActionType.MODIFY_FILE,
            file_path=path, locations=file_locations, intended_change=intended,
            reason_for_change=reason, expected_behavior="; ".join(expected),
            recommended_tests=tests, evidence_references=file_refs or reference_ids,
        ))
    diagnosis_id = _digest(diagnosis.model_dump(mode="json"))
    plan_data = {
        "diagnosis_id": diagnosis_id,
        "repository_fingerprint": repository_fingerprint,
        "root_cause_category": diagnosis.root_cause.category.value,
        "root_cause": diagnosis.root_cause.statement,
        "affected_files": files,
        "affected_locations": [item.model_dump(mode="json") for item in locations],
        "intended_change": intended,
        "reason_for_change": reason,
        "expected_behavior": "; ".join(expected),
        "recommended_tests": tests,
        "confidence": confidence.value,
        "evidence_references": reference_ids,
        "actions": [item.model_dump(mode="json") for item in actions],
    }
    plan_payload = {"plan_id": _digest(plan_data), **plan_data}
    return RepairPlan.model_validate_json(_canonical(plan_payload), strict=True)


def build_repair_request(
    plan: RepairPlan,
    diagnosis_request: DiagnosisRequest,
) -> RepairRequest:
    """Select only cited diagnosis evidence, redact it again, and impose repair limits."""
    if not isinstance(plan, RepairPlan) or not isinstance(diagnosis_request, DiagnosisRequest):
        raise InvalidRepairRequestError("plan and diagnosis_request have invalid types")
    try:
        plan = RepairPlan.model_validate_json(plan.model_dump_json(), strict=True)
        diagnosis_request = DiagnosisRequest.model_validate_json(diagnosis_request.model_dump_json(), strict=True)
    except (ValidationError, ValueError, TypeError):
        raise InvalidRepairRequestError("plan or diagnosis request failed model revalidation") from None
    source_by_id = {item.evidence_id: item for item in diagnosis_request.evidence}
    if not set(plan.evidence_references) <= set(source_by_id):
        raise InvalidRepairRequestError("repair plan references evidence absent from diagnosis request")
    selected = [source_by_id[evidence_id] for evidence_id in plan.evidence_references]
    remaining = MAX_REPAIR_EVIDENCE_CHARS
    evidence = []
    truncated_ids = []
    redacted_ids = []
    for item in selected:
        summary, summary_redacted = redact_secrets(item.summary)
        content, content_redacted = redact_secrets(item.content)
        per_item = min(MAX_REPAIR_EVIDENCE_ITEM_CHARS, remaining)
        safe_summary = summary[:min(len(summary), per_item, 300)]
        content_budget = max(0, per_item - len(safe_summary))
        safe_content = content[:content_budget]
        truncated = item.truncated or len(summary) > len(safe_summary) or len(content) > len(safe_content)
        if truncated:
            truncated_ids.append(item.evidence_id)
        if item.redacted or summary_redacted or content_redacted:
            redacted_ids.append(item.evidence_id)
        remaining -= len(safe_summary) + len(safe_content)
        evidence.append(RepairEvidence(
            evidence_id=item.evidence_id, source=item.source, summary=safe_summary or "Evidence",
            content=safe_content, file_path=item.file_path, line_number=item.line_number,
            symbol_name=item.symbol_name, redacted=item.redacted or summary_redacted or content_redacted,
            truncated=truncated,
        ))
    request_data = {
        "plan": plan.model_dump(mode="json"),
        "evidence": [item.model_dump(mode="json") for item in evidence],
        "allowed_files": plan.affected_files,
        "evidence_truncated": bool(truncated_ids),
        "truncated_evidence_ids": sorted(set(truncated_ids)),
        "redacted_evidence_ids": sorted(set(redacted_ids)),
    }
    request_id = _digest(request_data)
    request_payload = {"request_id": request_id, **request_data}
    return RepairRequest.model_validate_json(_canonical(request_payload), strict=True)


def _repository_files(report: PipelineReport) -> set[str]:
    # PipelineReport exposes parsed module paths from AST Analysis, while the
    # repository summary intentionally omits the scanner's full file inventory.
    stage = next((item for item in report.stages if item.stage is PipelineStage.AST_ANALYSIS), None)
    if stage is None or stage.status is not StageStatus.COMPLETED or not isinstance(stage.output, dict):
        raise RepairPlanningError("successful AST analysis is required to establish allowed paths")
    result = set()
    for item in stage.output.get("modules", []):
        if isinstance(item, dict) and isinstance(item.get("relative_file_path"), str):
            try:
                result.add(validate_relative_path(item["relative_file_path"]))
            except ValueError as error:
                raise RepairPlanningError("repository scan contains an invalid path") from error
    return result


def _diagnosis_references(diagnosis: DiagnosisResult) -> list[str]:
    refs = [*diagnosis.root_cause.evidence_references, *diagnosis.repair_strategy.evidence_references]
    for finding in diagnosis.findings:
        refs.extend(finding.evidence_references)
    for strategy in diagnosis.test_strategy:
        refs.extend(strategy.evidence_references)
    return sorted({item.evidence_id for item in refs})


def _digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _repository_fingerprint(value: str | None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RepairPlanningError("repository path is missing from deterministic report")
    try:
        normalized = str(Path(value).expanduser().resolve(strict=False))
    except (OSError, RuntimeError, ValueError) as error:
        raise RepairPlanningError("repository path could not be normalized") from error
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
