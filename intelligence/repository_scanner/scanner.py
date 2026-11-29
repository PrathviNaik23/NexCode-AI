"""Public integration point for repository file and language scanning."""

from pathlib import Path
from typing import TypedDict

from .file_analyzer import scan_files
from .language_detector import detect_languages


class ProjectScan(TypedDict):
    """Stable project scan result suitable for API serialization."""

    project_name: str
    project_path: str
    total_files: int
    languages: dict[str, int]
    files: list[dict[str, str | int]]


def scan_project(project_path: str | Path) -> ProjectScan:
    """Scan a local project and return repository metadata."""

    root = Path(project_path).resolve()

    files = scan_files(str(root))
    languages = detect_languages(files)

    return {
        "project_name": root.name,
        "project_path": str(root),
        "total_files": len(files),
        "languages": languages,
        "files": files,
    }
