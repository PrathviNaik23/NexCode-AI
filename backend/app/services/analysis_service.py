
"""Application service for repository analysis."""

from backend.app.schemas.analysis import AnalysisRequest
from backend.app.core.security import resolve_repository_path
from intelligence.orchestrator import (
    PipelineReport,
    PipelineRequestError,
    run_pipeline,
)


def analyze_repository(request: AnalysisRequest) -> PipelineReport:
    """Validate repository access and run the existing analysis pipeline."""
    repository_path = resolve_repository_path(request.repository_path)

    pipeline_request = request.to_pipeline_request(
        resolved_path=str(repository_path)
    )

    try:
        return run_pipeline(pipeline_request)
    except PipelineRequestError as error:
        raise ValueError("The repository analysis request is invalid.") from error
