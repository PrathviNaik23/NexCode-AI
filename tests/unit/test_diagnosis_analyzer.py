import json

import pytest

from intelligence.diagnosis_engine import (
    DiagnosisEvidence, DiagnosisMetadata, DiagnosisRequest, EmptyEvidenceError,
    EvidenceSource, FakeDiagnosisProvider, InvalidEvidenceReferenceError,
    MalformedDiagnosisOutputError,
    ProviderFailureError, analyze_diagnosis, build_diagnosis_request,
)
from intelligence.orchestrator import PipelineRequest, run_pipeline


def _response(evidence_id="E0001"):
    return json.dumps({
        "findings": [],
        "root_cause": {"category": "test_failure", "statement": "Assertion expectation is inconsistent",
            "claim_kind": "inference", "confidence": "medium",
            "evidence_references": [{"evidence_id": evidence_id, "claim_kind": "fact", "rationale": "Execution evidence"}],
            "affected_locations": []},
        "repair_strategy": {"recommendation": "Review the expected behavior and implementation." ,
            "evidence_references": [{"evidence_id": evidence_id, "claim_kind": "inference", "rationale": "Address the observed failure"}]},
        "test_strategy": [{"scenario": "Exercise the failing expectation", "expected_behavior": "The documented behavior is asserted.",
            "evidence_references": [{"evidence_id": evidence_id, "claim_kind": "inference", "rationale": "Test the observed failure"}]}],
        "limitations": [],
    })


def _request():
    return DiagnosisRequest(evidence=[DiagnosisEvidence(evidence_id="E0001",
        source=EvidenceSource.TEST_RESULT, summary="Execution", content='{"status":"failed"}')],
        metadata=DiagnosisMetadata(evidence_count=1, source_item_count=1))


def test_complete_diagnosis_flow_uses_bounded_request_and_structured_response(tmp_path):
    (tmp_path / "app.py").write_text("def run():\n    return 1\n")
    report = run_pipeline(PipelineRequest(repository_root=str(tmp_path)))
    request = build_diagnosis_request(report)
    provider = FakeDiagnosisProvider(_response(request.evidence[0].evidence_id))
    diagnosis = analyze_diagnosis(request, provider)
    assert diagnosis.root_cause.statement == "Assertion expectation is inconsistent"
    assert provider.calls == 1
    assert provider.last_prompt is not None


def test_empty_or_invalid_evidence_is_rejected_before_provider_call():
    provider = FakeDiagnosisProvider(_response())
    request = DiagnosisRequest.model_construct(evidence=[], metadata=None)
    with pytest.raises(EmptyEvidenceError):
        analyze_diagnosis(request, provider)
    assert provider.calls == 0


def test_malformed_output_and_hallucinated_evidence_reference_fail_cleanly():
    with pytest.raises(MalformedDiagnosisOutputError):
        analyze_diagnosis(_request(), FakeDiagnosisProvider("not json"))
    with pytest.raises(InvalidEvidenceReferenceError):
        analyze_diagnosis(_request(), FakeDiagnosisProvider(_response("E9999")))


def test_provider_failure_propagates_as_explicit_provider_error():
    class BrokenProvider:
        def diagnose(self, request, prompt):
            raise RuntimeError("do not leak this")

    with pytest.raises(ProviderFailureError, match="provider failed"):
        analyze_diagnosis(_request(), BrokenProvider())


def test_provider_receives_redacted_and_bounded_direct_request():
    request = DiagnosisRequest(evidence=[DiagnosisEvidence(evidence_id="E0001",
        source=EvidenceSource.TEST_RESULT, summary="Result", content='password="never-send-this"')],
        metadata=DiagnosisMetadata(evidence_count=1, source_item_count=1))
    provider = FakeDiagnosisProvider(_response())
    analyze_diagnosis(request, provider)
    assert "never-send-this" not in provider.last_prompt.render()
    assert "never-send-this" not in provider.last_request.evidence[0].content
    assert provider.last_request.evidence[0].redacted

