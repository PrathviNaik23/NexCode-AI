
"""Discover eligible files in a local project."""

import codecs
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

IGNORED_FILE_EXTENSIONS = {
    # Images
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
    ".ico", ".tiff", ".tif", ".svg",

    # Audio and video
    ".mp3", ".wav", ".ogg", ".flac", ".aac",
    ".mp4", ".mov", ".avi", ".mkv", ".webm",

    # Archives and disk images
    ".zip", ".rar", ".7z", ".tar", ".gz",
    ".bz2", ".xz", ".dmg", ".iso",

    # Executables and compiled files
    ".exe", ".dll", ".so", ".dylib", ".bin",
    ".pyc", ".pyo", ".class", ".o", ".obj",
    ".a", ".lib", ".jar", ".war",

    # Documents and office files
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx",

    # Fonts
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
}

MAX_FILE_SIZE_BYTES = 1_048_576
MAX_FILES_PER_SCAN = 10_000
BINARY_SAMPLE_SIZE_BYTES = 8_192


class ScannedFile(TypedDict):
    """Metadata returned for each eligible file."""

    name: str
    path: str
    extension: str
    size_bytes: int


def is_binary_file(
    file_path: Path,
    sample_size: int = BINARY_SAMPLE_SIZE_BYTES,
) -> bool:
    """Detect likely binary content by inspecting a small file sample.

    Files containing null bytes or invalid UTF-8 content are classified
    as binary. UTF-8 decoding uses an incremental decoder so a
    multibyte character split at the sample boundary is handled safely.

    This is a heuristic, not a universal binary-file detector.
    """
    if sample_size < 0:
        raise ValueError("sample_size cannot be negative")

    with file_path.open("rb") as file:
        sample = file.read(sample_size)
        reached_eof = len(sample) < sample_size

    if not sample:
        return False

    if b"\x00" in sample:
        return True

    decoder = codecs.getincrementaldecoder("utf-8-sig")()

    try:
        decoder.decode(sample, final=reached_eof)
    except UnicodeDecodeError:
        return True

    return False


def scan_files(project_path: str | Path) -> list[ScannedFile]:
    """Return eligible regular file metadata beneath project_path.

    Symbolic links, non-regular files, ignored extensions, detected
    binary files, oversized files, and files beyond the maximum scan
    count are skipped.

    Unreadable entries and directories are skipped.
    Invalid project paths raise FileNotFoundError or NotADirectoryError.
    """
    root = Path(project_path).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Project path does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(
            f"Project path is not a directory: {root}"
        )

    files: list[ScannedFile] = []
    seen_paths: set[str] = set()

    def ignore_walk_error(_error: OSError) -> None:
        """Continue scanning when a directory cannot be accessed."""

    for directory, dirnames, filenames in os.walk(
        root,
        topdown=True,
        onerror=ignore_walk_error,
        followlinks=False,
    ):
        if len(files) >= MAX_FILES_PER_SCAN:
            break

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
                metadata = path.lstat()

                if not stat.S_ISREG(metadata.st_mode):
                    continue

                extension = path.suffix.lower()

                if extension in IGNORED_FILE_EXTENSIONS:
                    continue

                size_bytes = metadata.st_size

                if size_bytes > MAX_FILE_SIZE_BYTES:
                    continue

                if is_binary_file(path):
                    continue

                relative_path = path.relative_to(root).as_posix()

            except (OSError, ValueError):
                continue

            if relative_path in seen_paths:
                continue

            seen_paths.add(relative_path)

            files.append(
                {
                    "name": path.name,
                    "path": relative_path,
                    "extension": extension,
                    "size_bytes": size_bytes,
                }
            )

    return files
