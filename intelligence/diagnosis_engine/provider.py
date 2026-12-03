"""Vendor-neutral diagnosis provider contract and deterministic test provider."""
from __future__ import annotations

import os
from typing import Protocol

from .errors import ProviderConfigurationError
from .models import DiagnosisRequest, DiagnosisResult
from .prompt import DiagnosisPrompt


class DiagnosisProvider(Protocol):
    """Provider receives only the bounded request and constructed prompt."""

    def diagnose(self, request: DiagnosisRequest, prompt: DiagnosisPrompt) -> str | dict | DiagnosisResult:
        """Return structured diagnosis JSON or a typed result."""


class FakeDiagnosisProvider:
    """Deterministic provider for tests and offline examples."""

    def __init__(self, response: str | dict | DiagnosisResult) -> None:
        self._response = response
        self.calls = 0
        self.last_request: DiagnosisRequest | None = None
        self.last_prompt: DiagnosisPrompt | None = None

    def diagnose(self, request: DiagnosisRequest, prompt: DiagnosisPrompt) -> str | dict | DiagnosisResult:
        self.calls += 1
        self.last_request = request
        self.last_prompt = prompt
        return self._response


def require_provider_configuration(env_var_name: str) -> None:
    """Check a secret's configured presence without returning or logging its value."""
    if not isinstance(env_var_name, str) or not env_var_name.strip():
        raise ProviderConfigurationError("provider credential environment variable name is required")
    if not os.environ.get(env_var_name):
        raise ProviderConfigurationError(f"provider configuration is missing required environment variable {env_var_name}")
