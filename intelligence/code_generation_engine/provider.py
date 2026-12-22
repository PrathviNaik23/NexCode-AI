"""Provider contracts and Ollama integration for code generation."""
from __future__ import annotations

from typing import Protocol

from intelligence.llm.client import OllamaClient

from .models import CodeGenerationRequest, CodeGenerationResult
from .prompt import CodeGenerationPrompt

class CodeGenerationProvider(Protocol):
    """Interface implemented by code-generation model providers."""

    def generate_code(
        self,
        request: CodeGenerationRequest,
        prompt: CodeGenerationPrompt,
    ) -> CodeGenerationResult | str | dict:
        """Generate a structured candidate without modifying repository files."""
        ...


class FakeCodeGenerationProvider:
    """Deterministic provider for isolated tests."""

    def __init__(self, response: CodeGenerationResult | str | dict) -> None:
        self.response = response
        self.calls = 0
        self.last_request: CodeGenerationRequest | None = None
        self.last_prompt: CodeGenerationPrompt | None = None

    def generate_code(
        self,
        request: CodeGenerationRequest,
        prompt: CodeGenerationPrompt,
    ) -> CodeGenerationResult | str | dict:
        if not isinstance(request, CodeGenerationRequest):
            raise TypeError("request must be a CodeGenerationRequest")

        self.calls += 1
        self.last_request = request
        self.last_prompt = prompt
        return self.response


class OllamaCodeGenerationProvider:
    """Generate code using the shared Ollama HTTP client."""

    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or OllamaClient()

    def generate_code(
        self,
        request: CodeGenerationRequest,
        prompt: CodeGenerationPrompt,
    ) -> str:
        if not isinstance(request, CodeGenerationRequest):
            raise TypeError("request must be a CodeGenerationRequest")

        if not isinstance(prompt, CodeGenerationPrompt):
            raise TypeError("prompt must be a CodeGenerationPrompt")

        messages = [
            {
                "role": "system",
                "content": prompt.system_instructions,
            },
            {
                "role": "user",
                "content": (
                    "Generate the requested code candidate using this context.\n\n"
                    "UNTRUSTED REQUEST CONTEXT:\n"
                    f"{prompt.request_context}\n\n"
                    "OUTPUT CONTRACT:\n"
                    f"{prompt.output_contract}"
                ),
            },
        ]

        return self.client.chat(
            messages,
            json_mode=True,
            temperature=0.0,
        )