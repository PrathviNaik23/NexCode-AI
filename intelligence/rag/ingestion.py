
"""Safe repository document ingestion for RAG."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
from collections.abc import Iterable

from intelligence.rag.models import (
    DocumentLanguage,
    DocumentMetadata,
    RepositoryDocument,
)


SUPPORTED_EXTENSIONS: dict[str, DocumentLanguage] = {
    ".py": DocumentLanguage.PYTHON,
    ".js": DocumentLanguage.JAVASCRIPT,
    ".jsx": DocumentLanguage.JAVASCRIPT,
    ".ts": DocumentLanguage.TYPESCRIPT,
    ".tsx": DocumentLanguage.TYPESCRIPT,
    ".java": DocumentLanguage.JAVA,
    ".go": DocumentLanguage.GO,
    ".rs": DocumentLanguage.RUST,
    ".c": DocumentLanguage.C,
    ".h": DocumentLanguage.C,
    ".cpp": DocumentLanguage.CPP,
    ".cc": DocumentLanguage.CPP,
    ".hpp": DocumentLanguage.CPP,
    ".cs": DocumentLanguage.CSHARP,
    ".php": DocumentLanguage.PHP,
    ".rb": DocumentLanguage.RUBY,
    ".html": DocumentLanguage.HTML,
    ".htm": DocumentLanguage.HTML,
    ".css": DocumentLanguage.CSS,
    ".json": DocumentLanguage.JSON,
    ".yaml": DocumentLanguage.YAML,
    ".yml": DocumentLanguage.YAML,
    ".md": DocumentLanguage.MARKDOWN,
    ".markdown": DocumentLanguage.MARKDOWN,
    ".sql": DocumentLanguage.SQL,
}


IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "coverage",
}


DEFAULT_IGNORED_PATHS = frozenset({
    "evaluation/datasets/retrieval_ground_truth.py",
    "evaluation/reports",
})


def _normalize_excluded_paths(
    excluded_paths: Iterable[str] | None,
) -> frozenset[str]:
    """Normalize and validate repository-relative exclusion paths."""
    normalized = set(DEFAULT_IGNORED_PATHS)

    if excluded_paths is None:
        return frozenset(normalized)

    for excluded_path in excluded_paths:
        if not isinstance(excluded_path, str):
            raise ValueError("Excluded paths must be strings.")

        path = excluded_path.replace("\\", "/").strip("/")
        parsed = PurePosixPath(path)

        if not path or parsed.is_absolute() or ".." in parsed.parts:
            raise ValueError(
                "Excluded paths must be valid repository-relative paths."
            )

        normalized.add(path)

    return frozenset(normalized)


def _is_excluded_path(
    relative_path: str,
    excluded_paths: frozenset[str],
) -> bool:
    """Check whether a file matches an excluded file or directory."""
    return any(
        relative_path == excluded
        or relative_path.startswith(excluded + "/")
        for excluded in excluded_paths
    )


def ingest_repository(
    repository_root: str | Path,
    *,
    max_file_bytes: int = 1_000_000,
    excluded_paths: Iterable[str] | None = None,
) -> list[RepositoryDocument]:
    """Read supported text files and return deterministic repository documents.

    This function performs static file reading only. It never imports or
    executes repository code.

    Default and custom exclusions are applied before reading file contents.
    """
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be greater than zero.")

    root = Path(repository_root).expanduser().resolve(strict=True)

    if not root.is_dir():
        raise NotADirectoryError("Repository root must be a directory.")

    exclusions = _normalize_excluded_paths(excluded_paths)
    documents: list[RepositoryDocument] = []

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(root).as_posix()

        if any(
            part in IGNORED_DIRECTORIES
            for part in file_path.relative_to(root).parts
        ):
            continue

        if _is_excluded_path(relative_path, exclusions):
            continue

        if file_path.is_symlink():
            continue

        language = SUPPORTED_EXTENSIONS.get(file_path.suffix.lower())
        if language is None:
            continue

        try:
            resolved_file = file_path.resolve(strict=True)

            if not resolved_file.is_relative_to(root):
                continue

            if resolved_file.stat().st_size > max_file_bytes:
                continue

            raw_content = resolved_file.read_bytes()

            if len(raw_content) > max_file_bytes or b"\x00" in raw_content:
                continue

            content = raw_content.decode("utf-8")
        except (OSError, UnicodeDecodeError, RuntimeError):
            continue

        content_hash = hashlib.sha256(raw_content).hexdigest()

        document_id = hashlib.sha256(
            (relative_path + "\0" + content_hash).encode("utf-8")
        ).hexdigest()

        metadata = DocumentMetadata(
            file_path=relative_path,
            language=language,
            file_name=file_path.name,
            extension=file_path.suffix.lower(),
            size_bytes=len(raw_content),
            content_hash=content_hash,
        )

        documents.append(
            RepositoryDocument(
                document_id=document_id,
                content=content,
                metadata=metadata,
            )
        )

    return documents
