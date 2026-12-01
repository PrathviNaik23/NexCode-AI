"""Typed data contracts for repository dependency analysis and graphs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intelligence.ast_engine.models import ImportedName


class DependencyModel(BaseModel):
    """Base model with strict field validation for dependency records."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DependencyKind(StrEnum):
    """Classification of an import target."""

    INTERNAL = "internal"
    EXTERNAL = "external"
    STDLIB = "stdlib"
    UNRESOLVED = "unresolved"


class DependencyInfo(DependencyModel):
    """One import relationship discovered in a source module."""

    source_module: str = Field(..., min_length=1)
    imported_module: str = Field(
        ..., min_length=1, description="Absolute import name after relative resolution when possible."
    )
    kind: DependencyKind
    imported_names: list[ImportedName] = Field(default_factory=list)
    relative_import_level: int = Field(default=0, ge=0)
    resolved_target_module: str | None = Field(default=None, min_length=1)
    resolved_target_file: str | None = Field(default=None, min_length=1)
    line_number: int = Field(..., ge=1)

    @model_validator(mode="after")
    def validate_resolution(self) -> DependencyInfo:
        """Keep resolved and unresolved target state internally consistent."""
        if self.kind is DependencyKind.UNRESOLVED and (
            self.resolved_target_module is not None
            or self.resolved_target_file is not None
        ):
            raise ValueError("unresolved dependencies cannot have resolved targets")
        if self.kind is DependencyKind.INTERNAL and self.resolved_target_module is None:
            raise ValueError("internal dependencies require a resolved target module")
        return self


class DependencyNode(DependencyModel):
    """A module represented in the dependency graph."""

    module_name: str = Field(..., min_length=1)


class DependencyEdge(DependencyModel):
    """A directed dependency from one module to another."""

    source_module: str = Field(..., min_length=1)
    target_module: str = Field(..., min_length=1)


class CircularDependency(DependencyModel):
    """A deterministic closed path describing a detected module cycle."""

    modules: list[str] = Field(..., min_length=2)


class DependencyGraphInfo(DependencyModel):
    """Serializable snapshot of dependency graph nodes, edges, and cycles."""

    nodes: list[DependencyNode] = Field(default_factory=list)
    edges: list[DependencyEdge] = Field(default_factory=list)
    cycles: list[CircularDependency] = Field(default_factory=list)


class DependencyAnalysis(DependencyModel):
    """Repository-wide dependency records produced from analyzed modules."""

    repository_root: str = Field(..., min_length=1)
    dependencies: list[DependencyInfo] = Field(default_factory=list)
