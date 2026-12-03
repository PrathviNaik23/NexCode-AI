import pytest

from intelligence.repair_engine import (
    FakeRepairProvider, PatchValidationStatus, RepairProviderError, generate_repair,
)
from repair_helpers import make_context, make_patch


def test_generator_returns_read_only_validated_candidate(tmp_path):
    _, _, _, plan, request = make_context(tmp_path)
    patch = make_patch(request)
    provider = FakeRepairProvider(patch)
    result = generate_repair(request, provider, str(tmp_path))
    assert result.plan == plan
    assert result.validation.status is PatchValidationStatus.VALID
    assert result.candidate_patch == patch
    assert (tmp_path / "app/service.py").read_text() == "def calculate(value):\n    return value + 1\n"
    assert provider.calls == 1
    assert str(tmp_path) not in provider.last_prompt.render()


def test_invalid_candidate_is_returned_without_becoming_valid_candidate(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request, expected_text="    return wrong_name\n")
    result = generate_repair(request, FakeRepairProvider(patch), str(tmp_path))
    assert result.validation.status is PatchValidationStatus.INVALID
    assert result.candidate_patch is None
    assert result.generated_patch == patch


def test_provider_failure_is_explicit_and_not_converted_to_fake_patch(tmp_path):
    _, _, _, _, request = make_context(tmp_path)

    class BrokenProvider:
        def generate_patch(self, request, prompt):
            raise RuntimeError("private provider detail")

    with pytest.raises(RepairProviderError, match="provider failed"):
        generate_repair(request, BrokenProvider(), str(tmp_path))
