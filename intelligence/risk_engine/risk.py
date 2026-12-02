"""High-level public entry points for module and file risk analysis."""

from __future__ import annotations

from intelligence.dependency_engine.graph import DependencyGraph

from .analyzer import RiskAnalysisError, collect_risk_signals
from .models import CodeChange, CodeChangeRisk, RiskScoringConfig
from .scoring import score_risk


def analyze_module_risk(
    graph: DependencyGraph,
    change: CodeChange,
    config: RiskScoringConfig | None = None,
) -> CodeChangeRisk:
    """Analyze engineering risk for a known changed module."""
    return _analyze(graph, change, config, by_file=False)


def analyze_file_risk(
    graph: DependencyGraph,
    change: CodeChange,
    config: RiskScoringConfig | None = None,
) -> CodeChangeRisk:
    """Analyze engineering risk for a file mapped to the declared module."""
    return _analyze(graph, change, config, by_file=True)


def _analyze(
    graph: DependencyGraph,
    change: CodeChange,
    config: RiskScoringConfig | None,
    *,
    by_file: bool,
) -> CodeChangeRisk:
    if config is not None and not isinstance(config, RiskScoringConfig):
        raise RiskAnalysisError("config must be a RiskScoringConfig")
    signals = collect_risk_signals(graph, change, by_file=by_file)
    summary = score_risk(change, signals.impact, signals.circular_dependency_involved, config)
    impact = signals.impact
    return CodeChangeRisk(
        changed_module=change.changed_module,
        changed_file=change.changed_file,
        risk_summary=summary,
        direct_dependents=sorted(item.module_name for item in impact.direct_dependents),
        transitive_dependents=sorted(item.module_name for item in impact.transitive_dependents),
        total_impacted_modules=impact.total_count,
        maximum_impact_distance=impact.maximum_impact_depth,
        changed_function_count=len(change.changed_functions),
        changed_class_count=len(change.changed_classes),
        public_api_changed=change.public_api_changed,
        circular_dependency_involved=signals.circular_dependency_involved,
    )
