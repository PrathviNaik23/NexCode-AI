
"""Repository analysis API routes."""

from fastapi import APIRouter, HTTPException

from backend.app.core.security import WorkspacePathError
from backend.app.schemas.analysis import AnalysisRequest, AnalysisResponse
from backend.app.services.analysis_service import analyze_repository

router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])


@router.post("", response_model=AnalysisResponse)
def analyze_repository_endpoint(
    request: AnalysisRequest,
) -> AnalysisResponse:
    """Run static intelligence analysis on an allowed repository."""
    try:
        report = analyze_repository(request)
        return AnalysisResponse(report=report)

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist.",
        ) from error

    except NotADirectoryError as error:
        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory.",
        ) from error

    except WorkspacePathError as error:
        raise HTTPException(
            status_code=403,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
