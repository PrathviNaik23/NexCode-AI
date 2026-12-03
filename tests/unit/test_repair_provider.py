from intelligence.repair_engine import FakeRepairProvider, build_repair_prompt
from repair_helpers import make_context, make_patch


def test_fake_provider_returns_structured_patch_without_external_service(tmp_path):
    _, _, _, _, request = make_context(tmp_path)
    patch = make_patch(request)
    provider = FakeRepairProvider(patch)
    result = provider.generate_patch(request, build_repair_prompt(request))
    assert result == patch
    assert provider.calls == 1
    assert provider.last_request == request
    assert provider.last_prompt is not None
