
"""Filesystem access validation for repository analysis."""

from pathlib import Path

from backend.app.core.config import get_workspace_root


class WorkspacePathError(ValueError):
    """Raised when a repository path is outside the allowed workspace."""


def resolve_repository_path(repository_path: str) -> Path:
    """Resolve and validate a repository path inside the allowed workspace."""
    workspace_root = get_workspace_root()

    try:
        resolved_path = Path(repository_path).expanduser().resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError("Repository path does not exist.") from error
    except (OSError, RuntimeError) as error:
        raise WorkspacePathError("Repository path could not be resolved.") from error

    if not resolved_path.is_relative_to(workspace_root):
        raise WorkspacePathError(
            "Repository path is outside the permitted workspace."
        )

    if not resolved_path.is_dir():
        raise NotADirectoryError("Repository path must be a directory.")

    return resolved_path
