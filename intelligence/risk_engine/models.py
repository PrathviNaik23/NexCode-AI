"""Strict data contracts for deterministic code change risk analysis."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskModel(BaseModel):
    """Shared strict Pydantic configuration for risk models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class RiskLevel(StrEnum):
    """Engineering risk bands; scores are not probabilities."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CodeChange(RiskModel):
    """Caller-provided, deterministic summary of a proposed code change."""

    changed_module: str = Field(..., min_length=1)
    changed_file: str | None = Field(default=None, min_length=1)
    changed_functions: list[str] = Field(default_factory=list)
    changed_classes: list[str] = Field(default_factory=list)
    public_api_changed: bool = False

    @model_validator(mode="after")
    def validate_change(self) -> CodeChange:
        if not self.changed_module.strip():
            raise ValueError("changed_module cannot be blank")
        if self.changed_file is not None and not self.changed_file.strip():
            raise ValueError("changed_file cannot be blank")
        for field_name, values in (
            ("changed_functions", self.changed_functions),
            ("changed_classes", self.changed_classes),
        ):
            if any(not value.strip() for value in values):
                raise ValueError(f"{field_name} entries cannot be blank")
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} cannot contain duplicates")
        return self


class RiskFactor(RiskModel):
    """One normalized signal and its contribution weight and explanation."""

    name: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=100.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_text(self) -> RiskFactor:
        if not self.name.strip() or not self.explanation.strip():
            raise ValueError("risk factor name and explanation cannot be blank")
        return self


class RiskSummary(RiskModel):
    """Bounded aggregate engineering risk score and its factor breakdown."""

    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: RiskLevel
    factors: list[RiskFactor] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_factors(self) -> RiskSummary:
        names = [factor.name for factor in self.factors]
        if len(names) != len(set(names)):
            raise ValueError("risk factor names must be unique")
        if names != sorted(names):
            raise ValueError("risk factors must be sorted by name")
        return self


class CodeChangeRisk(RiskModel):
    """Complete risk assessment with impact and change summary statistics."""

    changed_module: str = Field(..., min_length=1)
    changed_file: str | None = Field(default=None, min_length=1)
    risk_summary: RiskSummary
    direct_dependents: list[str] = Field(default_factory=list)
    transitive_dependents: list[str] = Field(default_factory=list)
    total_impacted_modules: int = Field(..., ge=0)
    maximum_impact_distance: int = Field(..., ge=0)
    changed_function_count: int = Field(..., ge=0)
    changed_class_count: int = Field(..., ge=0)
    public_api_changed: bool
    circular_dependency_involved: bool

    @model_validator(mode="after")
    def validate_impact_summary(self) -> CodeChangeRisk:
        if not self.changed_module.strip():
            raise ValueError("changed_module cannot be blank")
        if self.changed_file is not None and not self.changed_file.strip():
            raise ValueError("changed_file cannot be blank")
        if any(not name.strip() for name in (*self.direct_dependents, *self.transitive_dependents)):
            raise ValueError("dependent module names cannot be blank")
        if self.direct_dependents != sorted(set(self.direct_dependents)):
            raise ValueError("direct_dependents must be unique and sorted")
        if self.transitive_dependents != sorted(set(self.transitive_dependents)):
            raise ValueError("transitive_dependents must be unique and sorted")
        if set(self.direct_dependents) & set(self.transitive_dependents):
            raise ValueError("direct and transitive dependents must be disjoint")
        if self.changed_module in self.direct_dependents or self.changed_module in self.transitive_dependents:
            raise ValueError("changed module cannot be an impacted dependent")
        if self.total_impacted_modules != len(self.direct_dependents) + len(self.transitive_dependents):
            raise ValueError("total_impacted_modules does not match dependent lists")
        return self


class RiskScoringConfig(RiskModel):
    """Weights, diminishing-return scales, and score boundaries for risk scoring."""

    direct_dependency_weight: float = Field(default=0.22, ge=0.0, le=1.0)
    transitive_dependency_weight: float = Field(default=0.18, ge=0.0, le=1.0)
    distance_weight: float = Field(default=0.12, ge=0.0, le=1.0)
    changed_function_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    changed_class_weight: float = Field(default=0.08, ge=0.0, le=1.0)
    public_api_weight: float = Field(default=0.18, ge=0.0, le=1.0)
    cycle_weight: float = Field(default=0.12, ge=0.0, le=1.0)
    direct_dependency_scale: float = Field(default=5.0, gt=0.0)
    transitive_dependency_scale: float = Field(default=10.0, gt=0.0)
    distance_scale: float = Field(default=5.0, gt=0.0)
    changed_function_scale: float = Field(default=5.0, gt=0.0)
    changed_class_scale: float = Field(default=3.0, gt=0.0)
    medium_threshold: float = Field(default=25.0, ge=0.0, le=100.0)
    high_threshold: float = Field(default=50.0, ge=0.0, le=100.0)
    critical_threshold: float = Field(default=75.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_configuration(self) -> RiskScoringConfig:
        weights = (
            self.direct_dependency_weight,
            self.transitive_dependency_weight,
            self.distance_weight,
            self.changed_function_weight,
            self.changed_class_weight,
            self.public_api_weight,
            self.cycle_weight,
        )
        if sum(weights) <= 0:
            raise ValueError("at least one risk weight must be positive")
        if not self.medium_threshold < self.high_threshold < self.critical_threshold:
            raise ValueError("risk thresholds must be strictly increasing")
        return self
