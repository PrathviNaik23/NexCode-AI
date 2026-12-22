"""Docker-backed test execution adapter for validation workspaces."""

from __future__ import annotations

import os
from pathlib import Path

from intelligence.execution_engine.models import (
    TestExecutionRequest,
    TestRunResult,
)
from sandbox.docker_manager import (
    DockerConfigurationError,
    DockerManager,
)


def run_docker_tests(
    request: TestExecutionRequest,
    *,
    workspace_root: str | os.PathLike[str],
) -> TestRunResult:
    """Execute an authorized validation request inside a restricted container.

    Only the disposable workspace is mounted into the container. Host-specific
    environment variables and descriptor-based launch settings are not passed
    to Docker.
    """
    if not isinstance(request, TestExecutionRequest):
        raise DockerConfigurationError(
            "request must be a TestExecutionRequest"
        )

    image_id = os.getenv("NEXCODE_DOCKER_IMAGE")
    if not image_id:
        raise DockerConfigurationError(
            "NEXCODE_DOCKER_IMAGE is not configured"
        )

    docker_binary = os.getenv("NEXCODE_DOCKER_BINARY") or None

    workspace = Path(workspace_root)
    if not workspace.is_absolute():
        raise DockerConfigurationError(
            "validation workspace path must be absolute"
        )
    if workspace.is_symlink() or not workspace.is_dir():
        raise DockerConfigurationError(
            "validation workspace must be an existing non-symlink directory"
        )

    # Construct a fresh request. Never forward host environment paths or
    # descriptor-based launch settings into the container execution path.
    request_data = request.model_dump()
    request_data.update({
        "repository_root": str(workspace),
        "environment": {
            key: value
            for key, value in request.environment.items()
            if key in {"LANG", "LC_ALL", "LC_CTYPE"}
        },
    })

    container_request = TestExecutionRequest.model_validate(
        request_data,
        strict=True,
    )

    manager = DockerManager(
        image_id=image_id,
        docker_binary=docker_binary,
    )

    return manager.run_tests(
        container_request,
        workspace_root=workspace,
    )
