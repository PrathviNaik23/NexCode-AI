import pytest
from pydantic import ValidationError

from intelligence.orchestrator import (
    PipelineIssue, PipelineReport, PipelineStage, PipelineStatus, PipelineSummary,
    RepositorySummary, StageError, StageResult, StageStatus,
)


def _stages():
    return [StageResult(stage=stage, status=StageStatus.SKIPPED, reason="not applicable")
            for stage in PipelineStage]


def test_strict_stage_validation_and_report_json_serialization():
    with pytest.raises(ValidationError):
        StageResult(stage="unknown", status=StageStatus.PENDING)
    with pytest.raises(ValidationError):
        StageResult(stage=PipelineStage.AST_ANALYSIS, status=StageStatus.FAILED)
    report = PipelineReport(
        repository=RepositorySummary(project_name="repo", project_path="/repo", total_files=0),
        repository_root="/repo", status=PipelineStatus.COMPLETED,
        stages=_stages(),
        summary=PipelineSummary(total_stages=len(PipelineStage), completed=0, failed=0, skipped=len(PipelineStage)),
        warnings=[PipelineIssue(stage=PipelineStage.AST_ANALYSIS, code="parse", message="partial")],
    )
    assert report.model_dump()["status"] is PipelineStatus.COMPLETED
    assert '"repository_root":"/repo"' in report.model_dump_json()


def test_invalid_skipped_reason_and_summary_counts_fail_validation():
    with pytest.raises(ValidationError):
        StageResult(stage=PipelineStage.TEST_EXECUTION, status=StageStatus.SKIPPED)
    with pytest.raises(ValidationError):
        PipelineSummary(total_stages=2, completed=1, failed=0, skipped=0)
    with pytest.raises(ValidationError):
        StageResult(stage=PipelineStage.AST_ANALYSIS, status=StageStatus.FAILED,
                    error=StageError(code="bad", message="oops"), metadata={"z": 1, "a": 2})
