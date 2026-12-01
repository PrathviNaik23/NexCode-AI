"""Application service for scanning local projects."""

from pathlib import Path

from backend.app.schemas.project import ProjectScanRequest, ProjectScanResponse
from intelligence.repository_scanner.framework_detector import detect_frameworks
from intelligence.repository_scanner.scanner import scan_project as scan_repository


def scan_project(request: ProjectScanRequest) -> ProjectScanResponse:
    """Validate a project directory and return scanner metadata."""
    project_path = Path(request.project_path).expanduser().resolve()

    if not project_path.exists():
        raise FileNotFoundError(f"Project path does not exist: {project_path}")
    if not project_path.is_dir():
        raise NotADirectoryError(f"Project path is not a directory: {project_path}")

    result = scan_repository(project_path)
    return ProjectScanResponse(
        **result,
        frameworks=detect_frameworks(project_path),
    )
