"""Strict models for static test discovery, relevance, gaps, and planning."""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TestModel(BaseModel):
    """Shared strict validation configuration for test intelligence models."""

    model_config = ConfigDict(extra="forbid", strict=True)
    __test__: ClassVar[bool] = False
    __test__: ClassVar[bool] = False


class TestFramework(StrEnum):
    __test__ = False
    __test__ = False
    PYTEST = "pytest"
    UNITTEST = "unittest"
    UNKNOWN = "unknown"


class TestType(StrEnum):
    __test__ = False
    __test__ = False
    UNIT = "unit"
    INTEGRATION = "integration"
    E2E = "e2e"
    UNKNOWN = "unknown"


class TestConfidence(StrEnum):
    __test__ = False
    __test__ = False
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TestPriority(StrEnum):
    __test__ = False
    __test__ = False
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ParseIssueKind(StrEnum):
    __test__ = False
    __test__ = False
    PARSE_ERROR = "parse_error"
    READ_ERROR = "read_error"
    MISSING_FILE = "missing_file"
    PROJECT_PARSE_ERROR = "project_parse_error"


class TestTarget(TestModel):
    """A statically identified module, function, or class target."""

    module_name: str = Field(..., min_length=1)
    file_path: str | None = Field(default=None, min_length=1)
    function_name: str | None = Field(default=None, min_length=1)
    class_name: str | None = Field(default=None, min_length=1)
    symbol_name: str | None = Field(default=None, min_length=1)
    confidence: TestConfidence
    line_number: int | None = Field(default=None, ge=1)
    end_line_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_target(self) -> TestTarget:
        if not self.module_name.strip():
            raise ValueError("module_name cannot be blank")
        if self.function_name is None and self.class_name is None and self.symbol_name is None and self.file_path is None:
            raise ValueError("a target must identify a module, file, function, class, or symbol")
        if self.end_line_number is not None and self.line_number is not None and self.end_line_number < self.line_number:
            raise ValueError("end_line_number cannot precede line_number")
        return self


class TestCaseInfo(TestModel):
    """One statically discovered test function or test method."""

    test_id: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1, description="Import-style name of the test file.")
    test_name: str = Field(..., min_length=1)
    test_type: TestType
    framework: TestFramework
    line_number: int = Field(..., ge=1)
    targets: list[TestTarget] = Field(default_factory=list)
    imported_modules: list[str] = Field(default_factory=list)
    markers: list[str] = Field(default_factory=list)
    fixture_names: list[str] = Field(default_factory=list)
    source_available: bool = True

    @model_validator(mode="after")
    def validate_lists(self) -> TestCaseInfo:
        for name in ("imported_modules", "markers", "fixture_names"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be unique and sorted")
        target_keys = [
            (item.module_name, item.function_name or "", item.class_name or "", item.symbol_name or "", item.file_path or "")
            for item in self.targets
        ]
        if target_keys != sorted(set(target_keys)):
            raise ValueError("targets must be unique and sorted")
        return self

    @property
    def target_modules(self) -> list[str]:
        """Distinct code modules targeted by this test."""
        return sorted({target.module_name for target in self.targets})

    @property
    def target_functions(self) -> list[str]:
        """Distinct qualified function targets."""
        return sorted({target.function_name for target in self.targets if target.function_name})

    @property
    def target_classes(self) -> list[str]:
        """Distinct qualified class targets."""
        return sorted({target.class_name for target in self.targets if target.class_name})


class TestFixtureInfo(TestModel):
    """A statically discovered pytest fixture declaration."""

    fixture_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1)
    scope: str = "function"
    markers: list[str] = Field(default_factory=list)
    source_available: bool = True


class TestParseIssue(TestModel):
    """A source file that could not be completely analyzed."""

    file_path: str = Field(..., min_length=1)
    kind: ParseIssueKind
    message: str = Field(..., min_length=1)
    line_number: int | None = Field(default=None, ge=1)


class TestFileAnalysis(TestModel):
    """Test cases and fixtures found in one source file, with parse status."""

    file_path: str = Field(..., min_length=1)
    tests: list[TestCaseInfo] = Field(default_factory=list)
    fixtures: list[TestFixtureInfo] = Field(default_factory=list)
    parse_issue: TestParseIssue | None = None


class TestFileInfo(TestModel):
    """A discovered test source file, including empty or unreadable files."""

    file_path: str = Field(..., min_length=1)
    module_name: str = Field(..., min_length=1)
    source_available: bool
    parse_issue: TestParseIssue | None = None


class TestRelevanceReason(StrEnum):
    __test__ = False
    __test__ = False
    DIRECT_TARGET = "direct_target"
    IMPORTED_TARGET = "imported_target"
    DEPENDENCY_TARGET = "dependency_target"
    IMPACTED_MODULE = "impacted_module"
    SAME_MODULE = "same_module"
    FINDING_LOCATION_MATCH = "finding_location_match"


class RelevanceScoreComponent(TestModel):
    """A named relevance signal and its transparent point contribution."""

    reason: TestRelevanceReason
    points: int = Field(..., ge=0, le=100)
    explanation: str = Field(..., min_length=1)


class TestRelevanceInfo(TestModel):
    """One ranked test and the explicit signals supporting its relevance."""

    test_id: str = Field(..., min_length=1)
    score: int = Field(..., ge=0, le=100)
    reasons: list[TestRelevanceReason] = Field(default_factory=list)
    matched_targets: list[TestTarget] = Field(default_factory=list)
    score_breakdown: list[RelevanceScoreComponent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_relevance(self) -> TestRelevanceInfo:
        if self.reasons != sorted(set(self.reasons), key=lambda reason: reason.value):
            raise ValueError("reasons must be unique and sorted")
        if self.score_breakdown != sorted(self.score_breakdown, key=lambda item: item.reason.value):
            raise ValueError("score_breakdown must be sorted by reason")
        if self.score != min(100, sum(item.points for item in self.score_breakdown)):
            raise ValueError("score must equal the capped score breakdown")
        return self


class TestGapSeverity(StrEnum):
    __test__ = False
    __test__ = False
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TestCoverageGap(TestModel):
    """A conservative statement about a test scenario not found statically."""

    target: TestTarget
    scenario: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    severity: TestGapSeverity
    confidence: TestConfidence
    source_line: int | None = Field(default=None, ge=1)


class PlannedTestScenario(TestModel):
    """A future test scenario description without generated test source."""

    target: TestTarget
    scenario: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    priority: TestPriority
    confidence: TestConfidence


class TestGenerationPlan(TestModel):
    """A deterministic plan for possible future test generation."""

    target: TestTarget
    rationale: str = Field(..., min_length=1)
    scenarios: list[PlannedTestScenario] = Field(default_factory=list)
    suggested_test_type: TestType
    priority: TestPriority
    confidence: TestConfidence


class TestAnalysis(TestModel):
    """Repository-level test inventory, relevance, and conservative gap summary."""

    repository_root: str = Field(..., min_length=1)
    test_files: list[TestFileInfo] = Field(default_factory=list)
    tests: list[TestCaseInfo] = Field(default_factory=list)
    fixtures: list[TestFixtureInfo] = Field(default_factory=list)
    relevant_tests: list[TestRelevanceInfo] = Field(default_factory=list)
    coverage_gaps: list[TestCoverageGap] = Field(default_factory=list)
    generation_plans: list[TestGenerationPlan] = Field(default_factory=list)
    parse_issues: list[TestParseIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_order(self) -> TestAnalysis:
        if not self.repository_root.strip():
            raise ValueError("repository_root cannot be blank")
        if self.tests != sorted(self.tests, key=lambda item: (item.file_path, item.line_number, item.test_id)):
            raise ValueError("tests must be sorted deterministically")
        if self.test_files != sorted(self.test_files, key=lambda item: item.file_path):
            raise ValueError("test_files must be sorted deterministically")
        if self.fixtures != sorted(self.fixtures, key=lambda item: (item.file_path, item.line_number, item.name)):
            raise ValueError("fixtures must be sorted deterministically")
        if self.relevant_tests != sorted(self.relevant_tests, key=lambda item: (-item.score, item.test_id)):
            raise ValueError("relevant_tests must be sorted by score and test ID")
        if self.parse_issues != sorted(self.parse_issues, key=lambda item: (item.file_path, item.kind.value, item.message)):
            raise ValueError("parse_issues must be sorted deterministically")
        return self

    @property
    def total_tests(self) -> int:
        """Number of statically discovered test functions/methods."""
        return len(self.tests)
