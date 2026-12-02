"""Public API for deterministic Python static bug detection."""

from .analyzer import analyze_module, analyze_source, analyze_sources
from .detector import BugAnalysisError, BugDetector
from .models import (
    BugAnalysis,
    BugCategory,
    BugConfidence,
    BugFinding,
    BugSeverity,
)
from .rules import BugRule, default_bug_rules

__all__ = [
    "BugAnalysis",
    "BugAnalysisError",
    "BugCategory",
    "BugConfidence",
    "BugDetector",
    "BugFinding",
    "BugRule",
    "BugSeverity",
    "analyze_module",
    "analyze_source",
    "analyze_sources",
    "default_bug_rules",
]
