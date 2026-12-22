
from unittest.mock import MagicMock

from intelligence.diagnosis_engine import (
    DiagnosisEvidence,
    DiagnosisMetadata,
    DiagnosisRequest,
    EvidenceSource,
)
from intelligence.diagnosis_engine.prompt import build_prompt
from intelligence.repair_engine import RepairRequest
from intelligence.repair_engine.prompt import RepairPrompt
from intelligence.llm import (
    OllamaClient,
    OllamaDiagnosisProvider,
    OllamaRepairProvider,
)


def test_diagnosis_provider_requests_json():
    client = MagicMock(spec=OllamaClient)
    client.chat.return_value = '{"findings": []}'

    request = DiagnosisRequest(
        evidence=[
            DiagnosisEvidence(
                evidence_id="E0001",
                source=EvidenceSource.TEST_RESULT,
                summary="Result",
                content="failed",
            )
        ],
        metadata=DiagnosisMetadata(
            evidence_count=1,
            source_item_count=1,
        ),
    )

    prompt = build_prompt(request)
    provider = OllamaDiagnosisProvider(client)

    result = provider.diagnose(request, prompt)

    assert result == '{"findings": []}'
    client.chat.assert_called_once_with(
        [{"role": "user", "content": prompt.render()}],
        json_mode=True,
        temperature=0.0,
    )


def test_repair_provider_requests_json():
    request = RepairRequest.model_construct()

    prompt = RepairPrompt(
        system_instructions="Generate a candidate patch.",
        repair_evidence='{"evidence": []}',
        output_contract="Return GeneratedPatch JSON.",
    )

    client = MagicMock(spec=OllamaClient)
    client.chat.return_value = '{"files": []}'

    provider = OllamaRepairProvider(client)
    result = provider.generate_patch(request, prompt)

    assert result == '{"files": []}'
    client.chat.assert_called_once_with(
        [{"role": "user", "content": prompt.render()}],
        json_mode=True,
        temperature=0.0,
    )
