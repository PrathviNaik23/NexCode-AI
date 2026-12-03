import pytest

from intelligence.diagnosis_engine import (
    ClaimKind, Confidence, DiagnosisEvidence, DiagnosisMetadata, DiagnosisRequest,
    DiagnosisResult, EvidenceReference, EvidenceSource, FakeDiagnosisProvider,
    ProviderConfigurationError, ProviderFailureError, RepairStrategy, RootCause,
    RootCauseCategory, analyze_diagnosis, require_provider_configuration,
)


def test_fake_provider_success_is_offline_and_deterministic():
    request = DiagnosisRequest(evidence=[DiagnosisEvidence(evidence_id="E0001",
        source=EvidenceSource.TEST_RESULT, summary="Result", content="failed")],
        metadata=DiagnosisMetadata(evidence_count=1, source_item_count=1))
    response = DiagnosisResult(findings=[], root_cause=RootCause(
        category=RootCauseCategory.TEST_FAILURE, statement="Test failed", claim_kind=ClaimKind.FACT,
        confidence=Confidence.HIGH, evidence_references=[EvidenceReference(
            evidence_id="E0001", claim_kind=ClaimKind.FACT, rationale="Execution result")]),
        repair_strategy=RepairStrategy(recommendation="Review the expectation.",
            evidence_references=[EvidenceReference(evidence_id="E0001", claim_kind=ClaimKind.INFERENCE,
                                                   rationale="Guides a targeted review")]))
    provider = FakeDiagnosisProvider(response)
    assert analyze_diagnosis(request, provider) == response
    assert provider.calls == 1
    assert provider.last_request == request and provider.last_prompt is not None


def test_provider_exception_is_reported_without_fake_diagnosis():
    class FailingProvider:
        def diagnose(self, request, prompt):
            raise RuntimeError("private provider detail")

    request = DiagnosisRequest(evidence=[DiagnosisEvidence(evidence_id="E0001",
        source=EvidenceSource.TEST_RESULT, summary="Result", content="failed")],
        metadata=DiagnosisMetadata(evidence_count=1, source_item_count=1))
    with pytest.raises(ProviderFailureError, match="provider failed"):
        analyze_diagnosis(request, FailingProvider())


def test_missing_provider_configuration_is_clear_and_does_not_break_import(monkeypatch):
    monkeypatch.delenv("NEXCODE_DIAGNOSIS_TEST_KEY", raising=False)
    with pytest.raises(ProviderConfigurationError, match="NEXCODE_DIAGNOSIS_TEST_KEY"):
        require_provider_configuration("NEXCODE_DIAGNOSIS_TEST_KEY")
