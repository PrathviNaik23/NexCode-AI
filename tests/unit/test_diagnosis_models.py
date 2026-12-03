import pytest
from pydantic import ValidationError

from intelligence.diagnosis_engine import (
    ClaimKind, Confidence, DiagnosisEvidence, DiagnosisMetadata, DiagnosisRequest,
    DiagnosisResult, EvidenceReference, EvidenceSource, RepairStrategy, RootCause,
    RootCauseCategory, TestStrategy,
)


def _evidence():
    return DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.BUG_FINDING,
                             summary="Finding", content="evidence")


def test_models_are_strict_and_reject_extra_fields_and_invalid_enums():
    with pytest.raises(ValidationError):
        DiagnosisEvidence(evidence_id="E0001", source="invented", summary="x", content="y")
    with pytest.raises(ValidationError):
        DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.BUG_FINDING,
                         summary="x", content="y", unexpected="field")
    with pytest.raises(ValidationError):
        RootCause(category="invented", statement="x", claim_kind=ClaimKind.FACT,
                  confidence=Confidence.HIGH, evidence_references=[])


def test_result_serialization_round_trips_structured_contract():
    reference = EvidenceReference(evidence_id="E0001", claim_kind=ClaimKind.FACT, rationale="Finding reports issue")
    request = DiagnosisRequest(evidence=[_evidence()], metadata=DiagnosisMetadata(
        evidence_count=1, source_item_count=1))
    result = DiagnosisResult(
        findings=[], root_cause=RootCause(category=RootCauseCategory.LOGIC_ERROR,
            statement="Incorrect branch", claim_kind=ClaimKind.INFERENCE,
            confidence=Confidence.MEDIUM, evidence_references=[reference]),
        repair_strategy=RepairStrategy(recommendation="Review the branch condition.", evidence_references=[reference]),
        test_strategy=[TestStrategy(scenario="Boundary value", expected_behavior="Expected branch is selected.",
                                    evidence_references=[reference])],
    )
    restored = DiagnosisResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert request.model_dump(mode="json")["evidence"][0]["evidence_id"] == "E0001"


def test_classified_root_cause_requires_evidence_and_unknown_is_low_confidence():
    with pytest.raises(ValidationError):
        RootCause(category=RootCauseCategory.RUNTIME_ERROR, statement="Crash", claim_kind=ClaimKind.FACT,
                  confidence=Confidence.HIGH)
    with pytest.raises(ValidationError):
        RootCause(category=RootCauseCategory.UNKNOWN, statement="Unknown", claim_kind=ClaimKind.UNKNOWN,
                  confidence=Confidence.MEDIUM)
