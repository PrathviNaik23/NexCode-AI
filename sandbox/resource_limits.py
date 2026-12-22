
"""Strict resource limits for isolated NexCode AI execution."""
from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MIB = 1024 * 1024
GIB = 1024 * MIB


class ResourceLimits(BaseModel):
    """Validated upper bounds for a single container execution."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    cpus: float = Field(default=1.0, gt=0, le=4.0)
    memory_bytes: int = Field(
        default=512 * MIB,
        ge=64 * MIB,
        le=3 * GIB,
    )
    pids_limit: int = Field(default=64, ge=1, le=512)
    timeout_seconds: float = Field(default=120.0, gt=0, le=3600.0)

    max_stdout_bytes: int = Field(
        default=1_000_000,
        ge=0,
        le=20_000_000,
    )
    max_stderr_bytes: int = Field(
        default=1_000_000,
        ge=0,
        le=20_000_000,
    )
    tmpfs_size_bytes: int = Field(
        default=64 * MIB,
        ge=MIB,
        le=256 * MIB,
    )

    @field_validator("cpus", "timeout_seconds")
    @classmethod
    def finite_positive_values(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("resource limits must be finite")
        return value

    @model_validator(mode="after")
    def validate_tmpfs_memory(self) -> ResourceLimits:
        if self.tmpfs_size_bytes >= self.memory_bytes:
            raise ValueError(
                "tmpfs size must be smaller than the memory limit"
            )
        return self
