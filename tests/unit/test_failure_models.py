import pytest
from pydantic import ValidationError

from intelligence.failure_engine import (
    FailureAnalysis, FailureAnalysisStatus, FailureConfidence, FailureEvidence,
    FailureEvidenceType, FailureType, RootCauseCandidate, TracebackInfo,
)


def test_models_are_strict_and_scores_bounded():
    with pytest.raises(ValidationError):
        FailureEvidence(evidence_type=FailureEvidenceType.TRACEBACK_LOCATION,
                        description="loc", source="x.py", weight=101,
                        confidence=FailureConfidence.HIGH)
    with pytest.raises(ValidationError):
        RootCauseCandidate(file_path="x.py", score=101, confidence=FailureConfidence.HIGH,
                           explanation="ranking")
    trace = TracebackInfo(parser_confidence=FailureConfidence.LOW)
    candidate = RootCauseCandidate(file_path="app.py", score=0,
                                   confidence=FailureConfidence.LOW, explanation="weak")
    with pytest.raises(ValidationError):
        FailureAnalysis(status=FailureAnalysisStatus.POSSIBLE_ROOT_CAUSE,
                        failure_type=FailureType.APPLICATION_FAILURE, traceback=trace,
                        candidates=[candidate], primary_candidate=None,
                        confidence=FailureConfidence.LOW, explanation="uncertain", extra=1)
