"""Discover files in a local project without entering generated/vendor trees."""

import os
from pathlib import Path
from typing import TypedDict


IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".idea",
    ".vscode",
    "dist",
    "build",
}


class ScannedFile(TypedDict):
    """Stable metadata returned for each readable regular file."""

    name: str
    path: str
    extension: str
    size_bytes: int


def scan_files(project_path: str | Path) -> list[ScannedFile]:
    """Return file metadata beneath ``project_path``.

    Unreadable entries and directories are skipped. Invalid project paths raise
    ``FileNotFoundError`` or ``NotADirectoryError``.
    """
    root = Path(project_path).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Project path does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"Project path is not a directory: {root}")

    files: list[ScannedFile] = []
    seen_paths: set[str] = set()

    def ignore_walk_error(_error: OSError) -> None:
        """Continue scanning when a directory cannot be accessed."""

    for directory, dirnames, filenames in os.walk(
        root, topdown=True, onerror=ignore_walk_error, followlinks=False
    ):
        dirnames[:] = sorted(name for name in dirnames if name not in IGNORED_DIRECTORIES)
        for filename in sorted(filenames):
            path = Path(directory) / filename
            try:
                if not path.is_file():
                    continue
                size_bytes = path.stat().st_size
                relative_path = path.relative_to(root).as_posix()
            except (OSError, ValueError):
                # Entries can disappear or become inaccessible during a scan.
                continue

            if relative_path in seen_paths:
                continue
            seen_paths.add(relative_path)
            files.append(
                {
                    "name": path.name,
                    "path": relative_path,
                    "extension": path.suffix.lower(),
                    "size_bytes": size_bytes,
                }
            )

    return files
