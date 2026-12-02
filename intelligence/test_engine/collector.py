"""Deterministic static discovery of repository Python test files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .models import ParseIssueKind


class TestAnalysisError(ValueError):
    """Raised for invalid test-analysis inputs or repository paths."""

    __test__ = False

    __test__ = False


@dataclass(frozen=True, slots=True)
class CollectedTestFile:
    """A discovered test file and safe-to-read text, if available."""

    file_path: str
    module_name: str
    source: str | None
    issue_kind: ParseIssueKind | None = None
    issue_message: str | None = None


_IGNORED_DIRECTORIES = frozenset({
    ".git", ".hg", ".idea", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".tox", ".venv", ".vscode", "__pycache__", "build", "dist", "env",
    "node_modules", "venv", "vendor",
})


def collect_test_files(repository_root: str | Path) -> list[CollectedTestFile]:
    """Find conventional Python test files without importing or executing them.

    Discovery is O(F) in filesystem entries visited; candidate paths are
    deduplicated and sorted before reads. Symbolic links are skipped.
    """
    try:
        root = Path(repository_root).expanduser().resolve()
    except (TypeError, OSError) as error:
        raise TestAnalysisError(f"invalid repository root: {error}") from error
    if not root.exists():
        raise FileNotFoundError(f"Repository root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {root}")

    candidate_paths = sorted(set(_candidate_paths(root)))
    results: list[CollectedTestFile] = []
    for relative_path in candidate_paths:
        path = root / Path(relative_path)
        module_name = _module_name(relative_path)
        try:
            if path.is_symlink():
                continue
            source = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            results.append(CollectedTestFile(
                relative_path, module_name, None, ParseIssueKind.MISSING_FILE,
                "Test file disappeared before it could be read.",
            ))
        except (OSError, UnicodeError) as error:
            results.append(CollectedTestFile(
                relative_path, module_name, None, ParseIssueKind.READ_ERROR,
                f"Test file could not be read: {error}",
            ))
        else:
            results.append(CollectedTestFile(relative_path, module_name, source))
    return results


def _candidate_paths(root: Path) -> list[str]:
    candidates: list[str] = []

    def ignore_walk_error(_error: OSError) -> None:
        """Keep scanning other directories when one is unreadable."""

    for directory, dirnames, filenames in os.walk(
        root, topdown=True, onerror=ignore_walk_error, followlinks=False
    ):
        current = Path(directory)
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in _IGNORED_DIRECTORIES
            and not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = current / filename
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            parts = Path(relative).parts
            in_test_directory = any(part.lower() in {"test", "tests"} for part in parts[:-1])
            conventional_name = filename.startswith("test_") or filename.endswith("_test.py")
            if in_test_directory or conventional_name:
                candidates.append(relative)
    return candidates


def _module_name(relative_path: str) -> str:
    path = Path(relative_path)
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(part.replace("-", "_") for part in parts) or "tests"
