"""Stable errors raised by pipeline request/context setup."""


class OrchestratorError(ValueError):
    """Base exception for invalid orchestrator input or setup."""


class PipelineRequestError(OrchestratorError):
    """The caller supplied an invalid pipeline request."""


class InvalidRepositoryError(OrchestratorError):
    """The requested repository root cannot be used."""


