"""Shared deterministic setup for repair-engine unit tests."""
from __future__ import annotations

import hashlib

from intelligence.diagnosis_engine import (
    ClaimKind, Confidence, DiagnosisEvidence, DiagnosisRequest, DiagnosisResult,
    EvidenceLocation, EvidenceReference, EvidenceSource, RepairStrategy,
    RootCause, RootCauseCategory, TestStrategy, build_diagnosis_request,
)
from intelligence.orchestrator import PipelineRequest, run_pipeline
from intelligence.repair_engine import (
    GeneratedPatch, PatchFile, PatchHunk, PatchOperation, RepairActionType,
    build_repair_request, create_repair_plan,
)


ORIGINAL = "def calculate(value):\n    return value + 1\n"


def make_context(tmp_path):
    app = tmp_path / "app"
    tests = tmp_path / "tests"
    app.mkdir(exist_ok=True)
    tests.mkdir(exist_ok=True)
    (app / "service.py").write_text(ORIGINAL, encoding="utf-8")
    (tests / "test_service.py").write_text(
        "from app.service import calculate\ndef test_calculate():\n    assert calculate(1) == 2\n",
        encoding="utf-8",
    )
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path), changed_module="app.service"))
    diagnosis_request = build_diagnosis_request(report)
    item = next(evidence for evidence in diagnosis_request.evidence if evidence.file_path == "app/service.py")
    reference = EvidenceReference(evidence_id=item.evidence_id, claim_kind=ClaimKind.FACT,
                                  rationale="AST evidence identifies the module")
    diagnosis = DiagnosisResult(
        findings=[],
        root_cause=RootCause(
            category=RootCauseCategory.LOGIC_ERROR, statement="Calculation returns the wrong value",
            claim_kind=ClaimKind.INFERENCE, confidence=Confidence.MEDIUM,
            evidence_references=[reference],
            affected_locations=[EvidenceLocation(file_path="app/service.py")],
        ),
        repair_strategy=RepairStrategy(
            recommendation="Correct the calculation while preserving its public behavior.",
            evidence_references=[reference],
        ),
        test_strategy=[TestStrategy(
            scenario="Check the result for a representative input",
            expected_behavior="The calculated result matches the defined behavior.",
            evidence_references=[reference],
        )],
    )
    plan = create_repair_plan(diagnosis, diagnosis_request, report)
    repair_request = build_repair_request(plan, diagnosis_request)
    return diagnosis, diagnosis_request, report, plan, repair_request


def make_patch(request, *, expected_text="    return value + 1\n", replacement="    return value + 2\n"):
    digest = hashlib.sha256(ORIGINAL.encode("utf-8")).hexdigest()
    return GeneratedPatch(
        patch_id="candidate-1", plan_id=request.plan.plan_id, diagnosis_id=request.plan.diagnosis_id,
        summary="Update the calculation result.",
        files=[PatchFile(
            file_path="app/service.py", operation=RepairActionType.MODIFY_FILE,
            expected_original_sha256=digest,
            hunks=[PatchHunk(
                operation=PatchOperation.REPLACE, start_line=2, end_line=2,
                expected_text=expected_text, replacement_text=replacement,
            )],
        )],
    )
