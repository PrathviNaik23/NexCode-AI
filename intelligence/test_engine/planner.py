"""Convert conservative static test gaps into deterministic future plans."""

from __future__ import annotations

from collections.abc import Iterable

from .collector import TestAnalysisError
from .models import (
    PlannedTestScenario,
    TestCoverageGap,
    TestGenerationPlan,
    TestPriority,
    TestType,
)


def create_test_generation_plan(gaps: Iterable[TestCoverageGap]) -> list[TestGenerationPlan]:
    """Group gap scenarios into plans without producing test source code."""
    grouped: dict[tuple[str, str, str, str, str], list[TestCoverageGap]] = {}
    for gap in gaps:
        if not isinstance(gap, TestCoverageGap):
            raise TestAnalysisError("gaps must contain TestCoverageGap objects")
        target = gap.target
        key = (
            target.module_name,
            target.file_path or "",
            target.function_name or "",
            target.class_name or "",
            target.symbol_name or "",
        )
        grouped.setdefault(key, []).append(gap)

    plans: list[TestGenerationPlan] = []
    for key, target_gaps in grouped.items():
        target = target_gaps[0].target
        scenarios = [
            PlannedTestScenario(
                target=gap.target,
                scenario=gap.scenario,
                rationale=gap.reason,
                priority=_priority(gap.severity),
                confidence=gap.confidence,
            )
            for gap in sorted(target_gaps, key=lambda item: (item.source_line or 0, item.scenario))
        ]
        priority = min((item.priority for item in scenarios), key=_priority_order)
        confidence = max((item.confidence for item in scenarios), key=_confidence_order)
        rationale = " ".join(sorted({gap.reason for gap in target_gaps}))
        plans.append(TestGenerationPlan(
            target=target,
            rationale=rationale,
            scenarios=scenarios,
            suggested_test_type=TestType.UNIT,
            priority=priority,
            confidence=confidence,
        ))
    plans.sort(key=lambda plan: (
        _priority_order(plan.priority),
        plan.target.module_name,
        plan.target.function_name or plan.target.class_name or plan.target.symbol_name or "",
    ))
    return plans


def _priority(severity: object) -> TestPriority:
    value = getattr(severity, "value", severity)
    if value in {"high", "critical"}:
        return TestPriority.HIGH
    if value == "medium":
        return TestPriority.MEDIUM
    return TestPriority.LOW


def _priority_order(priority: TestPriority) -> int:
    return {TestPriority.HIGH: 0, TestPriority.MEDIUM: 1, TestPriority.LOW: 2}[priority]


def _confidence_order(confidence: object) -> int:
    value = getattr(confidence, "value", confidence)
    return {"high": 0, "medium": 1, "low": 2}.get(value, 3)
