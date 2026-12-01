from pydantic import BaseModel, Field, field_validator


class ProjectScanRequest(BaseModel):
    project_path: str = Field(
        ...,
        min_length=1,
        description="Absolute or relative path to the local project.",
    )

    @field_validator("project_path")
    @classmethod
    def validate_project_path(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Project path cannot be empty.")

        return value


class ProjectScanResponse(BaseModel):
    project_name: str
    project_path: str
    total_files: int
    languages: dict[str, int]
    frameworks: list[str]
    files: list[dict[str, str | int]]
