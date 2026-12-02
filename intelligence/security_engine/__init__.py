"""Public API for deterministic Python static security analysis."""

from .analyzer import analyze_module, analyze_source, analyze_sources
from .detector import SecurityAnalysisError, SecurityDetector
from .models import (
    SecurityAnalysis,
    SecurityCategory,
    SecurityConfidence,
    SecurityFinding,
    SecuritySeverity,
)
from .rules import SecurityRule, default_security_rules

__all__ = [
    "SecurityAnalysis",
    "SecurityAnalysisError",
    "SecurityCategory",
    "SecurityConfidence",
    "SecurityDetector",
    "SecurityFinding",
    "SecurityRule",
    "SecuritySeverity",
    "analyze_module",
    "analyze_source",
    "analyze_sources",
    "default_security_rules",
]
