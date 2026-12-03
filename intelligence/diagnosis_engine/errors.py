"""Explicit failures from evidence preparation and AI diagnosis."""


class DiagnosisError(ValueError):
    """Base class for expected diagnosis failures."""


class InvalidDiagnosisRequestError(DiagnosisError):
    pass


class EmptyEvidenceError(DiagnosisError):
    pass


class ProviderConfigurationError(DiagnosisError):
    pass


class ProviderFailureError(DiagnosisError):
    pass


class MalformedDiagnosisOutputError(DiagnosisError):
    pass


class DiagnosisSchemaError(DiagnosisError):
    pass


class InvalidEvidenceReferenceError(DiagnosisError):
    pass


class PromptSizeExceededError(DiagnosisError):
    pass
