import hashlib

import pytest

from intelligence.code_generation_engine.models import (
    CodeGenerationRequest,
    SourceFileContext,
)
from intelligence.code_generation_engine.prompt import (
    build_code_generation_prompt,
)
from intelligence.code_generation_engine.provider import (
    OllamaCodeGenerationProvider,
)


class FakeOllamaClient:
    def __init__(self, response="{}"):
        self.response = response
        self.calls = 0
        self.last_messages = None
        self.last_json_mode = None
        self.last_temperature = None

    def chat(self, messages, *, json_mode=False, temperature=0.0):
        self.calls += 1
        self.last_messages = messages
        self.last_json_mode = json_mode
        self.last_temperature = temperature
        return self.response


def make_request():
    content = "def calculate():\n    return 10\n"
    source = SourceFileContext(
        file_path="app/service.py",
        content=content,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
    )

    return CodeGenerationRequest(
        task="Improve the calculation function",
        language="python",
        target_files=["app/service.py"],
        source_files=[source],
    )


def test_ollama_provider_returns_model_response():
    client = FakeOllamaClient('{"summary":"Generated code","files":[]}')
    provider = OllamaCodeGenerationProvider(client)

    request = make_request()
    prompt = build_code_generation_prompt(request)

    response = provider.generate_code(request, prompt)

    assert response == '{"summary":"Generated code","files":[]}'
    assert client.calls == 1


def test_ollama_provider_uses_json_mode():
    client = FakeOllamaClient()
    provider = OllamaCodeGenerationProvider(client)

    request = make_request()
    prompt = build_code_generation_prompt(request)

    provider.generate_code(request, prompt)

    assert client.last_json_mode is True


def test_ollama_provider_uses_deterministic_temperature():
    client = FakeOllamaClient()
    provider = OllamaCodeGenerationProvider(client)

    request = make_request()
    prompt = build_code_generation_prompt(request)

    provider.generate_code(request, prompt)

    assert client.last_temperature == 0.0


def test_ollama_provider_sends_system_instructions():
    client = FakeOllamaClient()
    provider = OllamaCodeGenerationProvider(client)

    request = make_request()
    prompt = build_code_generation_prompt(request)

    provider.generate_code(request, prompt)

    assert client.last_messages[0]["role"] == "system"
    assert client.last_messages[0]["content"] == prompt.system_instructions


def test_ollama_provider_sends_untrusted_request_context():
    client = FakeOllamaClient()
    provider = OllamaCodeGenerationProvider(client)

    request = make_request()
    prompt = build_code_generation_prompt(request)

    provider.generate_code(request, prompt)

    user_message = client.last_messages[1]["content"]

    assert prompt.request_context in user_message
    assert prompt.output_contract in user_message
    assert "UNTRUSTED REQUEST CONTEXT" in user_message


def test_ollama_provider_rejects_invalid_request():
    provider = OllamaCodeGenerationProvider(FakeOllamaClient())
    prompt = build_code_generation_prompt(make_request())

    with pytest.raises(TypeError, match="CodeGenerationRequest"):
        provider.generate_code({"task": "invalid"}, prompt)


def test_ollama_provider_rejects_invalid_prompt():
    provider = OllamaCodeGenerationProvider(FakeOllamaClient())

    with pytest.raises(TypeError, match="CodeGenerationPrompt"):
        provider.generate_code(make_request(), "invalid")


def test_ollama_provider_does_not_call_client_for_invalid_inputs():
    client = FakeOllamaClient()
    provider = OllamaCodeGenerationProvider(client)

    with pytest.raises(TypeError):
        provider.generate_code({}, {})

    assert client.calls == 0
