
"""Typed Pydantic models for Python source structure and code intelligence."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ASTModel(BaseModel):
    """Common serialization and validation behavior for AST data models."""

    model_config = ConfigDict(extra="forbid")


class ImportedName(ASTModel):
    """A name imported from a module, including its optional local alias."""

    name: str = Field(..., min_length=1, description="Imported name.")
    alias: str | None = Field(default=None, description="Local alias, if declared.")


class ImportInfo(ASTModel):
    """One import statement, including relative-import level and source line."""

    module: str | None = Field(
        default=None,
        description="Imported module; null for a relative import from the current package.",
    )
    imported_names: list[ImportedName] = Field(
        default_factory=list,
        description="Names imported from the module; empty for a plain module import.",
    )
    relative_level: int = Field(
        default=0, ge=0, description="Leading dots in a relative from-import."
    )
    line_number: int = Field(..., ge=1, description="One-based source line number.")


class FunctionArgument(ASTModel):
    """A function parameter, its kind, and available annotation/default metadata."""

    name: str = Field(..., min_length=1)
    kind: Literal[
        "positional_only",
        "positional_or_keyword",
        "variadic_positional",
        "keyword_only",
        "variadic_keyword",
    ]
    annotation: str | None = Field(
        default=None, description="Source representation of the annotation, if present."
    )
    has_default: bool = Field(
        default=False, description="Whether a default value is declared."
    )


class FunctionInfo(ASTModel):
    """A function or method and its directly nested function definitions."""

    name: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1, description="One-based starting line.")
    end_line_number: int | None = Field(
        default=None, ge=1, description="One-based inclusive ending line, when available."
    )
    arguments: list[FunctionArgument] = Field(default_factory=list)
    return_annotation: str | None = Field(default=None)
    decorators: list[str] = Field(default_factory=list)
    is_async: bool = Field(default=False)
    nested_functions: list[FunctionInfo] = Field(default_factory=list)


class ClassInfo(ASTModel):
    """A class definition with its bases, decorators, methods, and nested classes."""

    name: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1, description="One-based starting line.")
    end_line_number: int | None = Field(
        default=None, ge=1, description="One-based inclusive ending line, when available."
    )
    base_classes: list[str] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)
    methods: list[FunctionInfo] = Field(default_factory=list)
    nested_classes: list[ClassInfo] = Field(default_factory=list)


class SyntaxErrorInfo(ASTModel):
    """Location and message for a source parsing failure."""

    message: str = Field(..., min_length=1)
    line_number: int | None = Field(default=None, ge=1)
    column_offset: int | None = Field(default=None, ge=0)
    end_line_number: int | None = Field(default=None, ge=1)
    end_column_offset: int | None = Field(default=None, ge=0)
    source_line: str | None = Field(default=None)


class CodeReference(ASTModel):
    """A typed source reference used for dependency relationships."""

    source_module: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    line_number: int | None = Field(default=None, ge=1)
    kind: str = Field(
        ..., min_length=1, description="Reference category, such as an import."
    )


class FunctionCallReference(ASTModel):
    """A function call discovered through static AST inspection."""

    source_module: str = Field(..., min_length=1)
    caller: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    line_number: int | None = Field(default=None, ge=1)
    kind: Literal[
        "name_call",
        "attribute_call",
        "dynamic_call",
    ]


class ModuleInfo(ASTModel):
    """Structural information and optional analysis references for one source file."""

    relative_file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    language: str = Field(default="python", min_length=1)
    imports: list[ImportInfo] = Field(default_factory=list)
    functions: list[FunctionInfo] = Field(default_factory=list)
    classes: list[ClassInfo] = Field(default_factory=list)
    syntax_error: SyntaxErrorInfo | None = Field(default=None)
    dependency_references: list[CodeReference] = Field(default_factory=list)
    call_references: list[FunctionCallReference] = Field(default_factory=list)


class CodeIntelligence(ASTModel):
    """Repository-level container for analyzed modules and graph data."""

    repository_path: str | None = Field(default=None)
    modules: list[ModuleInfo] = Field(default_factory=list)
    dependency_references: list[CodeReference] = Field(default_factory=list)
    call_references: list[FunctionCallReference] = Field(default_factory=list)
