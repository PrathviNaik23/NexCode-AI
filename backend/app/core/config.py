
"""Application configuration."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def get_workspace_root() -> Path:
    """Return the configured repository workspace root."""
    configured_root = os.getenv("NEXCODE_WORKSPACE_ROOT")

    root = Path(configured_root).expanduser() if configured_root else PROJECT_ROOT

    return root.resolve()
