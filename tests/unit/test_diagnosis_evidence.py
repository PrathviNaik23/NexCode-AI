from intelligence.diagnosis_engine import (
    DiagnosisLimits, EvidenceSource, build_diagnosis_request, redact_secrets,
)
from intelligence.orchestrator import PipelineRequest, run_pipeline


def _report(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app/service.py").write_text("def calculate(value):\n    return value + 1\n")
    return run_pipeline(PipelineRequest(repository_root=str(tmp_path), changed_module="app.service"))


def test_evidence_is_deterministic_attributed_and_uses_stable_ids(tmp_path):
    report = _report(tmp_path)
    first = build_diagnosis_request(report)
    second = build_diagnosis_request(report)
    assert first == second
    assert first.evidence[0].evidence_id == "E0001"
    assert [item.evidence_id for item in first.evidence] == sorted(item.evidence_id for item in first.evidence)
    assert EvidenceSource.AST_FUNCTION in {item.source for item in first.evidence}
    assert first.metadata.evidence_count == len(first.evidence)


def test_evidence_limits_record_truncation_and_omitted_items(tmp_path):
    request = build_diagnosis_request(
        _report(tmp_path),
        limits=DiagnosisLimits(max_evidence_items=2, max_chars_per_item=64,
                               max_total_evidence_chars=256, max_source_context_chars=32,
                               max_traceback_context_chars=32, max_prompt_chars=512),
    )
    assert len(request.evidence) <= 2
    assert request.metadata.omitted_item_count > 0
    assert request.metadata.evidence_truncated
    assert all(len(item.content) <= 64 for item in request.evidence)


def test_secret_redaction_removes_values_before_provider_use():
    safe, changed = redact_secrets('OPENAI_API_KEY="do-not-send" password: "also-private value" Bearer abc.def')
    assert changed
    assert "do-not-send" not in safe and "also-private value" not in safe and "abc.def" not in safe
    assert "[REDACTED]" in safe
