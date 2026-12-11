
"""API schemas for repository analysis."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intelligence.orchestrator import PipelineReport, PipelineRequest

from typing import Literal

class AnalysisRequest(BaseModel):
    """Validated API request for repository analysis."""

    model_config = ConfigDict(extra="forbid")

    repository_path: str = Field(min_length=1)
    changed_module: str | None = None
    changed_file: str | None = None
    changed_functions: list[str] = Field(default_factory=list)
    changed_classes: list[str] = Field(default_factory=list)
    public_api_changed: bool = False
    affected_modules: list[str] = Field(default_factory=list)
    affected_function: str | None = None
    affected_class: str | None = None
    execution_enabled: Literal[False] = False
    test_ids: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=300.0, gt=0, le=3600)

    @field_validator("repository_path")
    @classmethod
    def validate_repository_path(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Repository path cannot be empty.")
        return value

    def to_pipeline_request(self, resolved_path: str) -> PipelineRequest:
        """Convert the API request into the existing orchestrator request."""
        return PipelineRequest(
            repository_root=resolved_path,
            changed_module=self.changed_module,
            changed_file=self.changed_file,
            changed_functions=self.changed_functions,
            changed_classes=self.changed_classes,
            public_api_changed=self.public_api_changed,
            affected_modules=self.affected_modules,
            affected_function=self.affected_function,
            affected_class=self.affected_class,
            execution_enabled=self.execution_enabled,
            test_ids=self.test_ids,
            timeout_seconds=self.timeout_seconds,
        )


class AnalysisResponse(BaseModel):
    """Response containing the complete orchestrator report."""

    model_config = ConfigDict(extra="forbid")

    report: PipelineReport
