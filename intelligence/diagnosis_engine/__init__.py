"""Optional AI diagnosis over bounded deterministic engineering evidence."""
from .analyzer import analyze_diagnosis
from .errors import (
    DiagnosisError, DiagnosisSchemaError, EmptyEvidenceError,
    InvalidDiagnosisRequestError, InvalidEvidenceReferenceError,
    MalformedDiagnosisOutputError, PromptSizeExceededError,
    ProviderConfigurationError, ProviderFailureError,
)
from .evidence import build_diagnosis_request, redact_secrets
from .models import (
    ClaimKind, Confidence, DiagnosisEvidence, DiagnosisFinding, DiagnosisLimits,
    DiagnosisMetadata, DiagnosisRequest, DiagnosisResult, EvidenceLocation,
    EvidenceReference, EvidenceSource, RepairStrategy, RootCause,
    RootCauseCategory, TestStrategy,
)
from .parser import parse_diagnosis_output, validate_evidence_references
from .prompt import DiagnosisPrompt, build_prompt
from .provider import (
    DiagnosisProvider, FakeDiagnosisProvider, require_provider_configuration,
)

__all__ = [
    "ClaimKind", "Confidence", "DiagnosisError", "DiagnosisEvidence",
    "DiagnosisFinding", "DiagnosisLimits", "DiagnosisMetadata", "DiagnosisPrompt",
    "DiagnosisProvider", "DiagnosisRequest", "DiagnosisResult", "DiagnosisSchemaError",
    "EmptyEvidenceError", "EvidenceLocation", "EvidenceReference", "EvidenceSource",
    "FakeDiagnosisProvider", "InvalidDiagnosisRequestError", "InvalidEvidenceReferenceError",
    "MalformedDiagnosisOutputError", "PromptSizeExceededError", "ProviderConfigurationError",
    "ProviderFailureError", "RepairStrategy", "RootCause", "RootCauseCategory",
    "TestStrategy", "analyze_diagnosis", "build_diagnosis_request", "build_prompt",
    "parse_diagnosis_output", "redact_secrets", "require_provider_configuration",
    "validate_evidence_references",
]
