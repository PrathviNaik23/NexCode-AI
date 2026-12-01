"""Project scanning API routes."""

from fastapi import APIRouter, HTTPException

from backend.app.schemas.project import ProjectScanRequest, ProjectScanResponse
from backend.app.services.project_service import scan_project

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


@router.post("/scan", response_model=ProjectScanResponse)
def scan_project_endpoint(request: ProjectScanRequest) -> ProjectScanResponse:
    """Scan a local project directory."""
    try:
        return scan_project(request)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Project path does not exist.") from error
    except NotADirectoryError as error:
        raise HTTPException(status_code=400, detail="Project path must be a directory.") from error
