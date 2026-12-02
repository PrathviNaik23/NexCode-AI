"""Strict result models for deterministic dependency impact analysis."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImpactModel(BaseModel):
    """Base configuration for impact result models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class ImpactKind(StrEnum):
    """Whether an affected module directly or indirectly depends on a change."""

    DIRECT = "direct"
    TRANSITIVE = "transitive"


class ImpactedModule(ImpactModel):
    """A module that may be affected, with its shortest reverse path distance."""

    module_name: str = Field(..., min_length=1)
    relative_file_path: str | None = Field(default=None, min_length=1)
    impact_kind: ImpactKind
    distance: int = Field(..., ge=1)


class ImpactAnalysis(ImpactModel):
    """Deterministically ordered direct and transitive impact results."""

    changed_module: str = Field(..., min_length=1)
    direct_dependents: list[ImpactedModule] = Field(default_factory=list)
    transitive_dependents: list[ImpactedModule] = Field(default_factory=list)
    all_impacted_modules: list[ImpactedModule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_results(self) -> ImpactAnalysis:
        """Require unique, correctly classified and stably sorted result lists."""
        groups = (
            (self.direct_dependents, ImpactKind.DIRECT),
            (self.transitive_dependents, ImpactKind.TRANSITIVE),
            (self.all_impacted_modules, None),
        )
        for modules, expected_kind in groups:
            names = [module.module_name for module in modules]
            if len(names) != len(set(names)):
                raise ValueError("impact result lists cannot contain duplicate modules")
            if self.changed_module in names:
                raise ValueError("changed module cannot appear in impact results")
            if modules != sorted(modules, key=lambda module: (module.distance, module.module_name)):
                raise ValueError("impact result lists must be sorted by distance and module name")
            if expected_kind is not None and any(
                module.impact_kind is not expected_kind for module in modules
            ):
                raise ValueError("impact result has an incorrect impact kind")
        expected = {
            module.module_name: module
            for module in (*self.direct_dependents, *self.transitive_dependents)
        }
        if len(expected) != len(self.direct_dependents) + len(self.transitive_dependents):
            raise ValueError("a module cannot be both direct and transitive")
        if {module.module_name: module for module in self.all_impacted_modules} != expected:
            raise ValueError("all_impacted_modules must combine direct and transitive results")
        return self

    @property
    def direct_count(self) -> int:
        """Number of directly affected modules."""
        return len(self.direct_dependents)

    @property
    def transitive_count(self) -> int:
        """Number of indirectly affected modules."""
        return len(self.transitive_dependents)

    @property
    def total_count(self) -> int:
        """Total number of distinct affected modules."""
        return len(self.all_impacted_modules)

    @property
    def maximum_impact_depth(self) -> int:
        """Greatest shortest-path distance, or zero when there is no impact."""
        return max((item.distance for item in self.all_impacted_modules), default=0)
