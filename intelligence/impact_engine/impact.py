"""Compatibility import location for impact analyzer functions."""

from .analyzer import ImpactAnalysisError, analyze_file_impact, analyze_module_impact

__all__ = ["ImpactAnalysisError", "analyze_file_impact", "analyze_module_impact"]
