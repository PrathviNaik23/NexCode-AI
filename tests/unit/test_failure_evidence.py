from intelligence.failure_engine import (
    EVIDENCE_WEIGHTS, FailureConfidence, FailureEvidenceType, collect_failure_evidence,
    parse_traceback,
)


def test_evidence_weights_are_explicit_and_generic_evidence_is_stable():
    parsed = parse_traceback("Traceback (most recent call last):\n  File '/repo/a.py', line 2, in f\nAssertionError\n")
    evidence = collect_failure_evidence(traceback=parsed)
    assert evidence[0].evidence_type is FailureEvidenceType.ASSERTION_FAILURE
    assert evidence[0].weight == EVIDENCE_WEIGHTS[FailureEvidenceType.ASSERTION_FAILURE]
    assert collect_failure_evidence(traceback=parse_traceback("unparseable")) == []
