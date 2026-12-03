import json

import pytest

from intelligence.diagnosis_engine import (
    ClaimKind, Confidence, DiagnosisEvidence, DiagnosisSchemaError,
    EvidenceSource, InvalidEvidenceReferenceError, MalformedDiagnosisOutputError,
    parse_diagnosis_output, validate_evidence_references,
)


def _payload(reference="E0001"):
    return {
        "findings": [],
        "root_cause": {"category": "logic_error", "statement": "Branch is incorrect",
            "claim_kind": "inference", "confidence": "medium",
            "evidence_references": [{"evidence_id": reference, "claim_kind": "fact", "rationale": "Finding"}],
            "affected_locations": [{"file_path": "app/service.py", "line_number": 7, "symbol_name": "calculate"}]},
        "repair_strategy": {"recommendation": "Review branch condition.", "evidence_references": [
            {"evidence_id": reference, "claim_kind": "inference", "rationale": "Connected to finding"}]},
        "test_strategy": [{"scenario": "Boundary input", "expected_behavior": "Expected branch is taken.",
            "evidence_references": [{"evidence_id": reference, "claim_kind": "inference", "rationale": "Test the reported path"}]}],
        "limitations": [],
    }


def test_valid_output_and_location_reference_are_accepted():
    result = parse_diagnosis_output(json.dumps(_payload()))
    evidence = [DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.BUG_FINDING,
        summary="Finding", content="", file_path="app/service.py", line_number=7, symbol_name="calculate")]
    validate_evidence_references(result, evidence)
    assert result.root_cause.confidence is Confidence.MEDIUM
    assert result.root_cause.claim_kind is ClaimKind.INFERENCE


@pytest.mark.parametrize("raw", ["{broken", "", None])
def test_malformed_or_missing_output_is_reported(raw):
    with pytest.raises(MalformedDiagnosisOutputError):
        parse_diagnosis_output(raw)


def test_schema_enum_required_field_extra_field_and_unknown_reference_rejected():
    with pytest.raises(DiagnosisSchemaError):
        parse_diagnosis_output(json.dumps({"root_cause": {"category": "invented"}}))
    invalid_enum = _payload()
    invalid_enum["root_cause"]["category"] = "invented"
    with pytest.raises(DiagnosisSchemaError):
        parse_diagnosis_output(invalid_enum)
    payload = _payload()
    payload["extra"] = True
    with pytest.raises(DiagnosisSchemaError):
        parse_diagnosis_output(payload)
    payload = _payload("E9999")
    result = parse_diagnosis_output(payload)
    with pytest.raises(InvalidEvidenceReferenceError):
        validate_evidence_references(result, [DiagnosisEvidence(
            evidence_id="E0001", source=EvidenceSource.BUG_FINDING, summary="Finding", content="")])


def test_unreferenced_file_function_and_location_claims_are_rejected():
    payload = _payload()
    payload["root_cause"]["statement"] = "Failure is in other/module.py:99 via invented_call()"
    result = parse_diagnosis_output(payload)
    evidence = [DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.BUG_FINDING,
        summary="Finding", content="calculate", file_path="app/service.py", line_number=7,
        symbol_name="calculate")]
    with pytest.raises(InvalidEvidenceReferenceError):
        validate_evidence_references(result, evidence)


def test_parser_redacts_secret_fields_in_structured_provider_output():
    payload = _payload()
    payload["root_cause"]["statement"] = "password=provider-secret"
    result = parse_diagnosis_output(payload)
    assert "provider-secret" not in result.root_cause.statement


def test_parser_rejects_code_blocks_instead_of_returning_patch_content():
    payload = _payload()
    payload["repair_strategy"]["recommendation"] = "```python\ndef repair():\n    return True\n```"
    from intelligence.diagnosis_engine import DiagnosisSchemaError
    with pytest.raises(DiagnosisSchemaError, match="executable code"):
        parse_diagnosis_output(payload)


def test_test_pass_claim_requires_matching_execution_evidence():
    payload = _payload()
    payload["root_cause"]["statement"] = "All tests passed."
    result = parse_diagnosis_output(payload)
    evidence = [DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.BUG_FINDING,
        summary="Finding", content="bug evidence", file_path="app/service.py", line_number=7,
        symbol_name="calculate")]
    with pytest.raises(DiagnosisSchemaError, match="tests passed"):
        validate_evidence_references(result, evidence)
    execution_evidence = [DiagnosisEvidence(evidence_id="E0001", source=EvidenceSource.TEST_RESULT,
        summary="Execution", content='{"status":"passed"}', file_path="app/service.py", line_number=7,
        symbol_name="calculate")]
    validate_evidence_references(result, execution_evidence)
