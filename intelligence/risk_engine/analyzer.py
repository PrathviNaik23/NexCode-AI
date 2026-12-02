"""Validation and signal collection for code change risk analysis."""

from __future__ import annotations

from dataclasses import dataclass

from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.impact_engine import (
    ImpactAnalysis,
    ImpactAnalysisError,
    analyze_file_impact,
    analyze_module_impact,
)

from .models import CodeChange


class RiskAnalysisError(ValueError):
    """Raised when change information or graph metadata is invalid."""


@dataclass(frozen=True, slots=True)
class RiskSignals:
    """Validated graph impact and cycle signals used by the scorer."""

    impact: ImpactAnalysis
    circular_dependency_involved: bool


def collect_risk_signals(
    graph: DependencyGraph,
    change: CodeChange,
    *,
    by_file: bool = False,
) -> RiskSignals:
    """Resolve impact using the public impact API and collect cycle membership."""
    if not isinstance(change, CodeChange):
        raise RiskAnalysisError("change must be a CodeChange")
    if not isinstance(graph, DependencyGraph):
        raise RiskAnalysisError("graph must be a DependencyGraph")
    if not isinstance(by_file, bool):
        raise RiskAnalysisError("by_file must be a bool")
    if by_file:
        if change.changed_file is None:
            raise RiskAnalysisError("file risk analysis requires changed_file")
        try:
            impact = analyze_file_impact(graph, change.changed_file)
        except ImpactAnalysisError as error:
            raise RiskAnalysisError(str(error)) from error
        if impact.changed_module != change.changed_module:
            raise RiskAnalysisError(
                "changed_file maps to a different module than change.changed_module"
            )
    else:
        try:
            impact = analyze_module_impact(graph, change.changed_module)
        except ImpactAnalysisError as error:
            raise RiskAnalysisError(str(error)) from error
    return RiskSignals(
        impact=impact,
        circular_dependency_involved=change.changed_module in graph.cyclic_modules,
    )
