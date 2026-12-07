
"""Discover files in a local project without entering generated/vendor trees."""

import os
import stat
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

# Maximum size of an individual file accepted by the scanner (1 MB).
MAX_FILE_SIZE_BYTES = 1_048_576

# Maximum number of files accepted during a single repository scan.
MAX_FILES_PER_SCAN = 10_000


class ScannedFile(TypedDict):
    """Stable metadata returned for each readable regular file."""

    name: str
    path: str
    extension: str
    size_bytes: int


def scan_files(project_path: str | Path) -> list[ScannedFile]:
    """Return regular file metadata beneath project_path.

    Symbolic links, non-regular files, oversized files, and files beyond
    the maximum scan count are skipped.

    Unreadable entries and directories are skipped.
    Invalid project paths raise FileNotFoundError or NotADirectoryError.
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
        # Stop traversing once the maximum file count is reached.
        if len(files) >= MAX_FILES_PER_SCAN:
            break

        # Prevent traversal into ignored directories and directory symlinks.
        safe_directories = []

        for name in dirnames:
            if name in IGNORED_DIRECTORIES:
                continue

            directory_path = Path(directory) / name

            try:
                if directory_path.is_symlink():
                    continue
            except OSError:
                continue

            safe_directories.append(name)

        dirnames[:] = sorted(safe_directories)

        for filename in sorted(filenames):
            if len(files) >= MAX_FILES_PER_SCAN:
                break

            path = Path(directory) / filename

            try:
                # Inspect the entry itself without following symbolic links.
                metadata = path.lstat()

                if not stat.S_ISREG(metadata.st_mode):
                    continue

                size_bytes = metadata.st_size

                # Skip files exceeding the configured size limit.
                if size_bytes > MAX_FILE_SIZE_BYTES:
                    continue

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
