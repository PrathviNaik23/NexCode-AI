
"""Ollama adapters for NexCode AI diagnosis and repair."""
from __future__ import annotations

from intelligence.diagnosis_engine.models import DiagnosisRequest
from intelligence.diagnosis_engine.prompt import DiagnosisPrompt
from intelligence.repair_engine.models import RepairRequest
from intelligence.repair_engine.prompt import RepairPrompt

from .client import OllamaClient


class OllamaDiagnosisProvider:
    """Generate structured diagnosis output using Ollama."""

    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def diagnose(self, request: DiagnosisRequest, prompt: DiagnosisPrompt) -> str:
        if not isinstance(request, DiagnosisRequest):
            raise TypeError("request must be a DiagnosisRequest")

        if not isinstance(prompt, DiagnosisPrompt):
            raise TypeError("prompt must be a DiagnosisPrompt")

        return self.client.chat(
            [{"role": "user", "content": prompt.render()}],
            json_mode=True,
            temperature=0.0,
        )


class OllamaRepairProvider:
    """Generate structured candidate patches using Ollama."""

    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate_patch(self, request: RepairRequest, prompt: RepairPrompt) -> str:
        if not isinstance(request, RepairRequest):
            raise TypeError("request must be a RepairRequest")

        if not isinstance(prompt, RepairPrompt):
            raise TypeError("prompt must be a RepairPrompt")

        return self.client.chat(
            [{"role": "user", "content": prompt.render()}],
            json_mode=True,
            temperature=0.0,
        )
