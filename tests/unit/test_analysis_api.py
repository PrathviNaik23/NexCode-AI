
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core import security


client = TestClient(app)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated permitted workspace for API tests."""
    monkeypatch.setattr(
        security,
        "get_workspace_root",
        lambda: tmp_path.resolve(),
    )
    return tmp_path


def test_analysis_endpoint_returns_pipeline_report(workspace: Path) -> None:
    repository = workspace / "sample_project"
    repository.mkdir()
    (repository / "main.py").write_text(
        "def main():\n    return 'hello'\n",
        encoding="utf-8",
    )

    response = client.post(
        "/api/v1/analysis",
        json={"repository_path": str(repository)},
    )

    assert response.status_code == 200

    report = response.json()["report"]
    assert report["repository_root"] == str(repository.resolve())
    assert report["status"] == "completed"
    assert len(report["stages"]) == 11


def test_analysis_endpoint_returns_404_for_missing_repository(
    workspace: Path,
) -> None:
    response = client.post(
        "/api/v1/analysis",
        json={"repository_path": str(workspace / "missing")},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Repository path does not exist."
    }


def test_analysis_endpoint_rejects_file_path(workspace: Path) -> None:
    file_path = workspace / "main.py"
    file_path.write_text("pass\n", encoding="utf-8")

    response = client.post(
        "/api/v1/analysis",
        json={"repository_path": str(file_path)},
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Repository path must be a directory."
    }


def test_analysis_endpoint_rejects_path_outside_workspace(
    workspace: Path,
    tmp_path: Path,
) -> None:
    outside_repository = tmp_path.parent / "outside_repository"
    outside_repository.mkdir(exist_ok=True)

    response = client.post(
        "/api/v1/analysis",
        json={"repository_path": str(outside_repository)},
    )

    assert response.status_code == 403
    assert response.json() == {
        "detail": "Repository path is outside the permitted workspace."
    }


def test_analysis_endpoint_rejects_test_execution(
    workspace: Path,
) -> None:
    repository = workspace / "sample_project"
    repository.mkdir()

    response = client.post(
        "/api/v1/analysis",
        json={
            "repository_path": str(repository),
            "execution_enabled": True,
        },
    )

    assert response.status_code == 422


def test_analysis_endpoint_rejects_unknown_request_fields(
    workspace: Path,
) -> None:
    repository = workspace / "sample_project"
    repository.mkdir()

    response = client.post(
        "/api/v1/analysis",
        json={
            "repository_path": str(repository),
            "unexpected_field": "not_allowed",
        },
    )

    assert response.status_code == 422


def test_analysis_endpoint_rejects_empty_repository_path() -> None:
    response = client.post(
        "/api/v1/analysis",
        json={"repository_path": "   "},
    )

    assert response.status_code == 422
