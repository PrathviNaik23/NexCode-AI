from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.project import ProjectScanRequest
from backend.app.services import project_service

client = TestClient(app)


def test_scan_project_uses_repository_scanner_and_detects_frameworks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src" / "main.py"
    source.parent.mkdir()
    source.write_text("print('hello')", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("fastapi==0.1\n", encoding="utf-8")
    original_scan = project_service.scan_repository
    scanned_paths: list[Path] = []

    def recording_scan(path: str | Path) -> dict:
        scanned_paths.append(Path(path))
        return original_scan(path)

    monkeypatch.setattr(project_service, "scan_repository", recording_scan)
    result = project_service.scan_project(ProjectScanRequest(project_path=str(tmp_path)))

    assert scanned_paths == [tmp_path.resolve()]
    assert result.project_name == tmp_path.name
    assert result.project_path == str(tmp_path.resolve())
    assert result.total_files == 2
    assert result.languages == {"Python": 1}
    assert result.frameworks == ["FastAPI"]
    assert result.files[0]["path"] == "requirements.txt"


def test_scan_project_rejects_nonexistent_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        project_service.scan_project(
            ProjectScanRequest(project_path=str(tmp_path / "missing"))
        )


def test_scan_project_rejects_file_path(tmp_path: Path) -> None:
    file_path = tmp_path / "file.py"
    file_path.write_text("pass", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        project_service.scan_project(ProjectScanRequest(project_path=str(file_path)))


def test_scan_request_rejects_empty_or_whitespace_path() -> None:
    with pytest.raises(ValueError):
        ProjectScanRequest(project_path="")
    with pytest.raises(ValueError):
        ProjectScanRequest(project_path="   ")


def test_scan_endpoint_returns_response_structure(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("pass", encoding="utf-8")

    response = client.post(
        "/api/v1/projects/scan", json={"project_path": str(tmp_path)}
    )

    assert response.status_code == 200
    assert response.json() == {
        "project_name": tmp_path.name,
        "project_path": str(tmp_path.resolve()),
        "total_files": 1,
        "languages": {"Python": 1},
        "frameworks": [],
        "files": [
            {
                "name": "app.py",
                "path": "app.py",
                "extension": ".py",
                "size_bytes": 4,
            }
        ],
    }


def test_scan_endpoint_maps_path_errors_without_internal_details(tmp_path: Path) -> None:
    missing = client.post(
        "/api/v1/projects/scan", json={"project_path": str(tmp_path / "missing")}
    )
    file_path = tmp_path / "file.py"
    file_path.write_text("pass", encoding="utf-8")
    not_directory = client.post(
        "/api/v1/projects/scan", json={"project_path": str(file_path)}
    )
    invalid = client.post("/api/v1/projects/scan", json={"project_path": "   "})

    assert missing.status_code == 404
    assert missing.json() == {"detail": "Project path does not exist."}
    assert not_directory.status_code == 400
    assert not_directory.json() == {"detail": "Project path must be a directory."}
    assert invalid.status_code == 422
