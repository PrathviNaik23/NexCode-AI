"""Strict models for AI-generated code candidates."""
from __future__ import annotations

import hashlib
import re
import keyword
from enum import StrEnum
from pathlib import PurePosixPath

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_TASK_LENGTH = 12_000
MAX_FILE_CONTENT_BYTES = 1_000_000
MAX_TOTAL_CONTENT_BYTES = 5_000_000
MAX_SOURCE_CONTEXT_BYTES = 5_000_000
MAX_CANDIDATE_FILES = 50


class CodeGenerationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FileChangeType(StrEnum):
    CREATE = "create"
    MODIFY = "modify"

class CodeGenerationRequirements(CodeGenerationModel):
    """Structured requirements that generated code must satisfy."""

    required_classes: list[str] = Field(default_factory=list)

    required_functions: list[str] = Field(default_factory=list)

    required_methods: dict[str, list[str]] = Field(
        default_factory=dict
    )

    require_module_docstring: bool = False

    require_class_docstrings: bool = False

    require_function_docstrings: bool = False

    @field_validator("required_classes", "required_functions")
    @classmethod
    def validate_required_names(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("required names must be unique")

        for name in value:
            if not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(
                    f"invalid Python identifier in requirements: {name}"
                )

        return value

    @field_validator("required_methods")
    @classmethod
    def validate_required_methods(
        cls,
        value: dict[str, list[str]],
    ) -> dict[str, list[str]]:
        for class_name, methods in value.items():
            if (
                not class_name.isidentifier()
                or keyword.iskeyword(class_name)
            ):
                raise ValueError(
                    f"invalid required class identifier: {class_name}"
                )

            if len(methods) != len(set(methods)):
                raise ValueError(
                    f"required methods must be unique for {class_name}"
                )

            for method in methods:
                if (
                    not method.isidentifier()
                    or keyword.iskeyword(method)
                ):
                    raise ValueError(
                        f"invalid method identifier: {method}"
                    )

        return value

class SourceFileContext(CodeGenerationModel):
    """Trusted source snapshot supplied to the generation engine."""

    file_path: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        return _validate_relative_path(value)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("source content cannot contain NUL")
        if len(value.encode("utf-8")) > MAX_SOURCE_CONTEXT_BYTES:
            raise ValueError("source context exceeds the size limit")
        return value

    @model_validator(mode="after")
    def verify_source_hash(self) -> "SourceFileContext":
        actual = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if actual != self.sha256:
            raise ValueError("source SHA-256 does not match source content")
        return self


class CodeGenerationRequest(CodeGenerationModel):
    task: str = Field(min_length=10, max_length=MAX_TASK_LENGTH)
    language: str = Field(min_length=1, max_length=50)
    target_files: list[str] = Field(default_factory=list, max_length=MAX_CANDIDATE_FILES)
    source_files: list[SourceFileContext] = Field(
        default_factory=list,
        max_length=MAX_CANDIDATE_FILES,
    )
    constraints: list[str] = Field(default_factory=list, max_length=50)
    requirements: CodeGenerationRequirements = Field(
        default_factory=CodeGenerationRequirements
    )

    @field_validator("task", "language")
    @classmethod
    def non_blank_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("value must contain non-empty text without NUL")
        return value

    @field_validator("target_files")
    @classmethod
    def validate_target_files(cls, value: list[str]) -> list[str]:
        for path in value:
            _validate_relative_path(path)
        if value != sorted(set(value)):
            raise ValueError("target_files must be unique and sorted")
        return value

    @field_validator("constraints")
    @classmethod
    def validate_constraints(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or "\x00" in item for item in value):
            raise ValueError("constraints must be non-empty text without NUL")
        return value

    @model_validator(mode="after")
    def validate_source_context(self) -> "CodeGenerationRequest":
        paths = [item.file_path for item in self.source_files]

        if paths != sorted(set(paths)):
            raise ValueError("source files must be unique and sorted")

        if self.target_files and not set(paths).issubset(self.target_files):
            raise ValueError("source files must be included in target_files")

        total_bytes = sum(
            len(item.content.encode("utf-8"))
            for item in self.source_files
        )
        if total_bytes > MAX_SOURCE_CONTEXT_BYTES:
            raise ValueError("total source context exceeds the size limit")

        return self


class GeneratedFile(CodeGenerationModel):
    file_path: str = Field(min_length=1, max_length=500)
    change_type: FileChangeType
    content: str = Field(min_length=1)
    expected_original_sha256: str | None = None

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        return _validate_relative_path(value)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("generated content cannot contain NUL")
        if len(value.encode("utf-8")) > MAX_FILE_CONTENT_BYTES:
            raise ValueError("generated file exceeds the content size limit")
        return value

    @field_validator("expected_original_sha256")
    @classmethod
    def validate_hash(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError("expected_original_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def validate_change_identity(self) -> "GeneratedFile":
        if self.change_type is FileChangeType.CREATE:
            if self.expected_original_sha256 is not None:
                raise ValueError("new files cannot have an original content hash")

        if self.change_type is FileChangeType.MODIFY:
            if self.expected_original_sha256 is None:
                raise ValueError("modified files require an original content hash")

        return self


class CodeGenerationResult(CodeGenerationModel):
    summary: str = Field(min_length=1, max_length=2_000)
    files: list[GeneratedFile] = Field(
        min_length=1,
        max_length=MAX_CANDIDATE_FILES,
    )

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("summary must contain non-empty text without NUL")
        return value

    @model_validator(mode="after")
    def validate_candidate(self) -> "CodeGenerationResult":
        paths = [item.file_path for item in self.files]

        if paths != sorted(set(paths)):
            raise ValueError("generated files must be unique and sorted")

        total_bytes = sum(
            len(item.content.encode("utf-8"))
            for item in self.files
        )
        if total_bytes > MAX_TOTAL_CONTENT_BYTES:
            raise ValueError("candidate exceeds the total content size limit")

        return self


def _validate_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("file path must be non-empty text without NUL")

    if "\\" in value:
        raise ValueError("file paths must use forward slashes")

    path = PurePosixPath(value)

    if path.is_absolute() or value.startswith("~"):
        raise ValueError("absolute paths are not allowed")

    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("file path contains an unsafe component")

    if path.as_posix() != value:
        raise ValueError("file path must be normalized")

    return value
