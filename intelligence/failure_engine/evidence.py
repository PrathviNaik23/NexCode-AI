"""Deterministic evidence weights used by the failure candidate ranker."""
from __future__ import annotations

from intelligence.execution_engine.models import TestExecutionResult, TestRunResult
from intelligence.test_engine.models import TestCaseInfo

from .models import FailureConfidence, FailureEvidence, FailureEvidenceType
from .models import TracebackInfo

# Points are additive, capped at 100: an exact runtime location is strongest;
# static test relationships and change overlap are supporting signals only.
EVIDENCE_WEIGHTS: dict[FailureEvidenceType, int] = {
    FailureEvidenceType.TRACEBACK_LOCATION: 40,
    FailureEvidenceType.FUNCTION_REFERENCE: 24,
    FailureEvidenceType.CLASS_REFERENCE: 20,
    FailureEvidenceType.DIRECT_DEPENDENCY: 14,
    FailureEvidenceType.TRANSITIVE_DEPENDENCY: 8,
    FailureEvidenceType.IMPACTED_MODULE: 10,
    FailureEvidenceType.CHANGED_CODE: 18,
    FailureEvidenceType.SOURCE_CONTEXT: 4,
    FailureEvidenceType.FAILING_TEST: 18,
    FailureEvidenceType.ASSERTION_FAILURE: 8,
    FailureEvidenceType.EXCEPTION_TYPE: 6,
}

EVIDENCE_WEIGHT_RATIONALE: dict[FailureEvidenceType, str] = {
    FailureEvidenceType.TRACEBACK_LOCATION: "highest base weight: a runtime frame gives an exact observed location, but not proof of causality",
    FailureEvidenceType.FUNCTION_REFERENCE: "strong static support: the failing test explicitly targets this function",
    FailureEvidenceType.CLASS_REFERENCE: "strong static support: the failing test explicitly targets this class",
    FailureEvidenceType.DIRECT_DEPENDENCY: "moderate support: one known internal dependency edge from a tested target",
    FailureEvidenceType.TRANSITIVE_DEPENDENCY: "weak support: multiple dependency edges make the relationship less direct",
    FailureEvidenceType.IMPACTED_MODULE: "weak support: impact is a relationship signal, not runtime failure evidence",
    FailureEvidenceType.CHANGED_CODE: "moderate support only when overlapping; changed code is never assumed causal",
    FailureEvidenceType.SOURCE_CONTEXT: "small corroborating weight: source presence or context does not establish a defect",
    FailureEvidenceType.FAILING_TEST: "test-location evidence identifies the test and is not application-cause evidence",
    FailureEvidenceType.ASSERTION_FAILURE: "small category signal: assertion failures can arise from either test or application behavior",
    FailureEvidenceType.EXCEPTION_TYPE: "small category signal: exception kind alone does not locate the cause",
}


def make_evidence(
    evidence_type: FailureEvidenceType,
    description: str,
    source: str,
    confidence: FailureConfidence,
) -> FailureEvidence:
    """Create a typed evidence record using the documented stable weight table."""
    weight = EVIDENCE_WEIGHTS[evidence_type]
    explanation = f"{description} (weight {weight}: {EVIDENCE_WEIGHT_RATIONALE[evidence_type]}.)"
    return FailureEvidence(
        evidence_type=evidence_type, description=explanation, source=source,
        weight=weight, confidence=confidence,
    )


def collect_failure_evidence(
    *, execution_result: TestRunResult | TestExecutionResult | None = None,
    test_case: TestCaseInfo | None = None,
    traceback: TracebackInfo | None = None,
) -> list[FailureEvidence]:
    """Collect generic execution/test/exception evidence without inferring cause.

    Location-specific evidence is attached by ``rank_root_causes``. This helper
    exposes the non-location signals for callers and keeps their weights stable.
    """
    items: list[FailureEvidence] = []
    if test_case is not None:
        items.append(make_evidence(
            FailureEvidenceType.FAILING_TEST,
            "The identified test case is reported as failed.", test_case.test_id,
            FailureConfidence.MEDIUM,
        ))
    if traceback is not None and traceback.exception_type:
        kind = FailureEvidenceType.ASSERTION_FAILURE if traceback.exception_type.endswith("AssertionError") else FailureEvidenceType.EXCEPTION_TYPE
        items.append(make_evidence(
            kind, f"The traceback reports {traceback.exception_type}.",
            traceback.exception_type, traceback.parser_confidence,
        ))
    if execution_result is not None and getattr(execution_result, "timed_out", False):
        items.append(make_evidence(
            FailureEvidenceType.EXCEPTION_TYPE, "The test process exceeded its timeout.",
            "execution.timeout", FailureConfidence.HIGH,
        ))
    return sorted(items, key=lambda item: (item.evidence_type.value, item.source, item.description))
