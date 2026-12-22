"""Typed errors for the shared LLM integration."""


class LLMError(Exception):
    """Base exception for LLM integration failures."""


class LLMConfigurationError(LLMError):
    """Invalid LLM configuration."""


class LLMConnectionError(LLMError):
    """Unable to communicate with the model provider."""


class LLMResponseError(LLMError):
    """Invalid or unexpected provider response."""


class LLMTimeoutError(LLMError):
    """The model request exceeded its timeout."""


class LLMResponseTooLargeError(LLMError):
    """The provider response exceeded the configured size limit."""