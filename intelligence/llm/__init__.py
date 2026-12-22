"""Shared LLM integration."""
from .providers import OllamaDiagnosisProvider, OllamaRepairProvider
from .client import OllamaClient, OllamaConfig
from .errors import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMTimeoutError,
)

__all__ = [
    "OllamaClient",
    "OllamaConfig",
    "LLMError",
    "LLMConfigurationError",
    "LLMConnectionError",
    "LLMResponseError",
    "LLMResponseTooLargeError",
    "LLMTimeoutError",
    "OllamaDiagnosisProvider",
    "OllamaRepairProvider",
]