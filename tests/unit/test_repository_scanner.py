
from pathlib import Path

import pytest

import intelligence.repository_scanner.file_analyzer as file_analyzer

from intelligence.repository_scanner.file_analyzer import (
    MAX_FILE_SIZE_BYTES,
    scan_files,
)
from intelligence.repository_scanner.language_detector import detect_languages
from intelligence.repository_scanner.scanner import scan_project
from intelligence.repository_scanner.framework_detector import detect_frameworks


def test_scan_project_scans_nested_files_and_returns_stable_metadata(tmp_path: Path):
    (tmp_path / "src" / "nested").mkdir(parents=True)
    (tmp_path / "src" / "main.py").write_text("print('hello')")
    (tmp_path / "src" / "nested" / "app.ts").write_text("export {}")

    result = scan_project(tmp_path)

    assert result == {
        "project_name": tmp_path.name,
        "project_path": str(tmp_path.resolve()),
        "total_files": 2,
        "languages": {"Python": 1, "TypeScript": 1},
        "files": [
            {"name": "main.py", "path": "src/main.py", "extension": ".py", "size_bytes": 14},
            {"name": "app.ts", "path": "src/nested/app.ts", "extension": ".ts", "size_bytes": 9},
        ],
    }


def test_scan_files_ignores_generated_and_dependency_directories(tmp_path: Path):
    ignored = (
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".idea",
        ".vscode",
        "dist",
        "build",
    )

    for directory in ignored:
        target = tmp_path / directory
        target.mkdir()
        (target / "hidden.py").write_text("pass")

    (tmp_path / "buildable.py").write_text("pass")

    files = scan_files(tmp_path)

    assert [record["path"] for record in files] == ["buildable.py"]


def test_scan_files_skips_file_and_directory_symlinks(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()

    outside_file = tmp_path / "outside.py"
    outside_file.write_text("outside")

    outside_directory = tmp_path / "outside_directory"
    outside_directory.mkdir()
    (outside_directory / "hidden.py").write_text("hidden")

    regular_file = project / "main.py"
    regular_file.write_text("print('hello')")

    internal_file_link = project / "internal_link.py"
    internal_file_link.symlink_to(regular_file)

    external_file_link = project / "external_link.py"
    external_file_link.symlink_to(outside_file)

    external_directory_link = project / "external_directory"
    external_directory_link.symlink_to(
        outside_directory,
        target_is_directory=True,
    )

    files = scan_files(project)

    assert [record["path"] for record in files] == ["main.py"]


@pytest.mark.parametrize(
    ("file_size", "should_be_included"),
    [
        (MAX_FILE_SIZE_BYTES - 1, True),
        (MAX_FILE_SIZE_BYTES, True),
        (MAX_FILE_SIZE_BYTES + 1, False),
    ],
)
def test_scan_files_enforces_maximum_file_size(
    tmp_path: Path,
    file_size: int,
    should_be_included: bool,
):
    test_file = tmp_path / "sample.py"
    test_file.write_bytes(b"x" * file_size)

    files = scan_files(tmp_path)

    if should_be_included:
        assert len(files) == 1
        assert files[0]["path"] == "sample.py"
        assert files[0]["size_bytes"] == file_size
    else:
        assert files == []


def test_scan_files_enforces_maximum_file_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(file_analyzer, "MAX_FILES_PER_SCAN", 3)

    for index in range(5):
        (tmp_path / f"file_{index:02d}.py").write_text("print('hello')")

    files = scan_files(tmp_path)

    assert len(files) == 3
    assert [record["path"] for record in files] == [
        "file_00.py",
        "file_01.py",
        "file_02.py",
    ]


@pytest.mark.parametrize(
    "extension",
    [
        ".png",
        ".jpg",
        ".mp4",
        ".zip",
        ".exe",
        ".pyc",
        ".pdf",
        ".docx",
        ".woff2",
    ],
)
def test_scan_files_skips_binary_file_extensions(
    tmp_path: Path,
    extension: str,
):
    (tmp_path / f"sample{extension}").write_bytes(b"binary-content")

    files = scan_files(tmp_path)

    assert files == []


def test_scan_files_keeps_unknown_file_extensions(tmp_path: Path):
    (tmp_path / "custom.sourceformat").write_text(
        "This is a custom text source file.",
        encoding="utf-8",
    )

    files = scan_files(tmp_path)

    assert len(files) == 1
    assert files[0]["path"] == "custom.sourceformat"
    assert files[0]["extension"] == ".sourceformat"


def test_invalid_project_paths_raise_clear_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        scan_files(tmp_path / "missing")

    file_path = tmp_path / "file.py"
    file_path.write_text("pass")

    with pytest.raises(NotADirectoryError):
        scan_project(file_path)


def test_detect_languages_accepts_paths_metadata_and_extension_variants():
    files = [
        "src/MAIN.PY",
        Path("component.TS"),
        {"extension": "JS"},
        {"extension": ".py"},
        {"name": "readme.MD"},
        {"path": "styles.scss"},
    ]

    assert detect_languages(files) == {
        "Python": 2,
        "JavaScript": 1,
        "Markdown": 1,
        "SCSS": 1,
        "TypeScript": 1,
    }


def test_detect_languages_ignores_missing_or_invalid_metadata():
    assert detect_languages(
        [
            None,
            1,
            {},
            {"extension": None},
            {"extension": []},
            {"name": None},
            {"path": "no_extension"},
        ]
    ) == {}

    assert detect_languages(None) == {}
    assert detect_languages("single.py") == {}


def test_language_counts_use_deterministic_tie_order():
    files = ["z.py", "a.js", "b.ts", "c.js", "d.py", "e.ts"]

    expected = {"JavaScript": 2, "Python": 2, "TypeScript": 2}

    assert detect_languages(files) == expected
    assert detect_languages(reversed(files)) == expected


def test_detect_frameworks_requires_declared_dependencies(tmp_path: Path):
    (tmp_path / "package.json").write_text("{}")

    assert detect_frameworks(tmp_path) == []


def test_detect_fastapi(tmp_path: Path):
    requirements = tmp_path / "requirements.txt"

    requirements.write_text(
        "fastapi==0.115.0\n"
        "uvicorn[standard]>=0.34.0\n"
        "# django==5.0.0\n",
        encoding="utf-8",
    )

    frameworks = detect_frameworks(str(tmp_path))

    assert frameworks == ["FastAPI"]


def test_detect_react(tmp_path: Path):
    package_json = tmp_path / "package.json"

    package_json.write_text(
        """
        {
            "dependencies": {
                "react": "^19.0.0"
            }
        }
        """,
        encoding="utf-8",
    )

    frameworks = detect_frameworks(str(tmp_path))

    assert frameworks == ["React"]


def test_detect_multiple_frameworks(tmp_path: Path):
    requirements = tmp_path / "requirements.txt"

    requirements.write_text(
        "fastapi==0.115.0\n"
        "django==5.0.0\n",
        encoding="utf-8",
    )

    frameworks = detect_frameworks(str(tmp_path))

    assert frameworks == ["Django", "FastAPI"]


def test_detect_frameworks_handles_missing_and_malformed_dependency_files(
    tmp_path: Path,
):
    assert detect_frameworks(tmp_path) == []

    (tmp_path / "requirements.txt").write_text(
        "fastapi==0.1\n",
        encoding="utf-8",
    )

    (tmp_path / "package.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    assert detect_frameworks(tmp_path) == ["FastAPI"]


@pytest.mark.parametrize(
    "package_json",
    [
        "[]",
        '{"dependencies": []}',
        '{"dependencies": {"react": null}}',
    ],
)
def test_detect_frameworks_ignores_invalid_package_json_shapes(
    tmp_path: Path,
    package_json: str,
):
    (tmp_path / "package.json").write_text(package_json, encoding="utf-8")

    assert detect_frameworks(tmp_path) == []


def test_detect_frameworks_normalizes_python_package_names(tmp_path: Path):
    (tmp_path / "requirements.txt").write_text(
        "FASTAPI[standard]>=0.100; python_version >= '3.10'\n",
        encoding="utf-8",
    )

    assert detect_frameworks(tmp_path) == ["FastAPI"]
