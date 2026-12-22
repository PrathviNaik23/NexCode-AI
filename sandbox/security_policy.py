
"""Mandatory security policy for NexCode AI containers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SecurityPolicy(BaseModel):
    """Fail-closed security requirements for generated-code execution.

    The disposable workspace is the only permitted bind mount.
    The Docker manager must never mount the original repository,
    Docker socket, home directory, or other host paths.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    network_mode: Literal["none"] = "none"

    read_only_rootfs: Literal[True] = True

    run_as_uid: int = Field(
        default=65532,
        ge=1,
        le=2_147_483_647,
    )
    run_as_gid: int = Field(
        default=65532,
        ge=1,
        le=2_147_483_647,
    )

    drop_all_capabilities: Literal[True] = True
    no_new_privileges: Literal[True] = True

    privileged: Literal[False] = False
    mount_docker_socket: Literal[False] = False
    allow_additional_mounts: Literal[False] = False

    workspace_mount_target: Literal["/workspace"] = "/workspace"
