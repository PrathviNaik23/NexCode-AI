from pathlib import Path

import pytest

from intelligence.test_engine import TestAnalysisError, collect_test_files
import intelligence.test_engine.collector as collector


def test_collects_conventional_nested_test_paths_in_sorted_order(tmp_path: Path):
    (tmp_path / "tests" / "nested").mkdir(parents=True)
    (tmp_path / "tests" / "nested" / "helper.py").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "service_test.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "test_api.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "ordinary.py").write_text("", encoding="utf-8")
    found = collect_test_files(tmp_path)
    assert [item.file_path for item in found] == [
        "src/service_test.py", "src/test_api.py", "tests/nested/helper.py"
    ]
    assert all(item.source == "" and item.issue_kind is None for item in found)


def test_ignored_directories_are_not_scanned(tmp_path: Path):
    for directory in (".venv", "node_modules", ".git", "build", "vendor"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "test_fake.py").write_text("def test_fake(): pass\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_real.py").write_text("", encoding="utf-8")
    assert [item.file_path for item in collect_test_files(tmp_path)] == ["tests/test_real.py"]


def test_duplicate_discovery_paths_are_deduplicated(tmp_path: Path, monkeypatch):
    (tmp_path / "test_once.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(collector, "_candidate_paths", lambda _root: ["test_once.py", "test_once.py"])
    assert len(collect_test_files(tmp_path)) == 1


def test_missing_repository_and_file_read_failure_are_distinguished(tmp_path: Path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        collect_test_files(tmp_path / "missing")
    (tmp_path / "test_read.py").write_text("", encoding="utf-8")
    original = Path.read_text

    def broken_read(path, *args, **kwargs):
        if path.name == "test_read.py":
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", broken_read)
    item = collect_test_files(tmp_path)[0]
    assert item.source is None
    assert item.issue_kind.value == "read_error"
