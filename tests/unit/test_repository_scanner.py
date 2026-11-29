from pathlib import Path

import pytest

from intelligence.repository_scanner.file_analyzer import scan_files
from intelligence.repository_scanner.language_detector import detect_languages
from intelligence.repository_scanner.scanner import scan_project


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
    ignored = (".git", ".venv", "venv", "__pycache__", "node_modules", ".idea", ".vscode", "dist", "build")
    for directory in ignored:
        target = tmp_path / directory
        target.mkdir()
        (target / "hidden.py").write_text("pass")
    (tmp_path / "buildable.py").write_text("pass")

    files = scan_files(tmp_path)

    assert [record["path"] for record in files] == ["buildable.py"]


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
        [None, 1, {}, {"extension": None}, {"extension": []}, {"name": None}, {"path": "no_extension"}]
    ) == {}
    assert detect_languages(None) == {}
    assert detect_languages("single.py") == {}


def test_language_counts_use_deterministic_tie_order():
    files = ["z.py", "a.js", "b.ts", "c.js", "d.py", "e.ts"]

    expected = {"JavaScript": 2, "Python": 2, "TypeScript": 2}
    assert detect_languages(files) == expected
    assert detect_languages(reversed(files)) == expected
