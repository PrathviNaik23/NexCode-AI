"""Explainable normalization and aggregation of engineering risk signals."""

from __future__ import annotations

import math

from intelligence.impact_engine.models import ImpactAnalysis

from .models import CodeChange, RiskFactor, RiskLevel, RiskScoringConfig, RiskSummary


def diminishing_score(count: int, scale: float) -> float:
    """Map a non-negative count to 0..100 with diminishing returns.

    The function ``100 * count / (count + scale)`` keeps large repositories
    bounded while making the configured scale the count at which a signal
    reaches 50. It is a heuristic engineering score, not a probability.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("scale must be a positive number")
    return 0.0 if count == 0 else 100.0 * count / (count + scale)


def risk_level_for_score(score: float, config: RiskScoringConfig | None = None) -> RiskLevel:
    """Assign a deterministic risk band using configured lower boundaries."""
    configuration = config or RiskScoringConfig()
    if not isinstance(configuration, RiskScoringConfig):
        raise TypeError("config must be a RiskScoringConfig")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
        raise ValueError("score must be between 0 and 100")
    if score < configuration.medium_threshold:
        return RiskLevel.LOW
    if score < configuration.high_threshold:
        return RiskLevel.MEDIUM
    if score < configuration.critical_threshold:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


def score_risk(
    change: CodeChange,
    impact: ImpactAnalysis,
    circular_dependency_involved: bool,
    config: RiskScoringConfig | None = None,
) -> RiskSummary:
    """Calculate normalized factor scores and their weighted mean."""
    configuration = config or RiskScoringConfig()
    if not isinstance(configuration, RiskScoringConfig):
        raise TypeError("config must be a RiskScoringConfig")
    if not isinstance(change, CodeChange):
        raise TypeError("change must be a CodeChange")
    if not isinstance(impact, ImpactAnalysis):
        raise TypeError("impact must be an ImpactAnalysis")
    if not isinstance(circular_dependency_involved, bool):
        raise TypeError("circular_dependency_involved must be a bool")

    specs: list[tuple[str, float, float, str]] = [
        (
            "changed_classes",
            diminishing_score(len(change.changed_classes), configuration.changed_class_scale),
            configuration.changed_class_weight,
            f"{len(change.changed_classes)} changed class(es); count is normalized with diminishing returns.",
        ),
        (
            "changed_functions",
            diminishing_score(len(change.changed_functions), configuration.changed_function_scale),
            configuration.changed_function_weight,
            f"{len(change.changed_functions)} changed function(s); count is normalized with diminishing returns.",
        ),
        (
            "circular_dependency",
            100.0 if circular_dependency_involved else 0.0,
            configuration.cycle_weight,
            "Changed module belongs to a cyclic dependency component." if circular_dependency_involved
            else "Changed module does not belong to a cyclic dependency component.",
        ),
        (
            "direct_dependents",
            diminishing_score(impact.direct_count, configuration.direct_dependency_scale),
            configuration.direct_dependency_weight,
            f"{impact.direct_count} direct dependent(s); count is normalized with diminishing returns.",
        ),
        (
            "maximum_impact_distance",
            diminishing_score(impact.maximum_impact_depth, configuration.distance_scale),
            configuration.distance_weight,
            f"Maximum reverse dependency distance is {impact.maximum_impact_depth}.",
        ),
        (
            "public_api_change",
            100.0 if change.public_api_changed else 0.0,
            configuration.public_api_weight,
            "Caller marked a public API change." if change.public_api_changed
            else "Caller did not mark a public API change.",
        ),
        (
            "transitive_dependents",
            diminishing_score(impact.transitive_count, configuration.transitive_dependency_scale),
            configuration.transitive_dependency_weight,
            f"{impact.transitive_count} transitive dependent(s); count is normalized with diminishing returns.",
        ),
    ]
    total_weight = sum(weight for _, _, weight, _ in specs)
    factors = [
        RiskFactor(
            name=name,
            score=round(score, 2),
            weight=weight / total_weight,
            explanation=explanation,
        )
        for name, score, weight, explanation in sorted(specs)
    ]
    aggregate = sum(factor.score * factor.weight for factor in factors)
    bounded_score = round(min(100.0, max(0.0, aggregate)), 2)
    return RiskSummary(
        risk_score=bounded_score,
        risk_level=risk_level_for_score(bounded_score, configuration),
        factors=factors,
    )
