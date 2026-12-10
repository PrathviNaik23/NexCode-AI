
"""Typed shared state reused by deterministic pipeline stages."""
from __future__ import annotations

import ast
from pathlib import Path

from intelligence.ast_engine.models import CodeIntelligence
from intelligence.bug_engine.models import BugAnalysis
from intelligence.code_graph.models import FunctionCodeGraphInfo
from intelligence.dependency_engine.graph import DependencyGraph
from intelligence.dependency_engine.models import DependencyAnalysis
from intelligence.execution_engine.models import TestRunResult
from intelligence.failure_engine.models import FailureAnalysis
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.risk_engine.models import CodeChangeRisk
from intelligence.security_engine.models import SecurityAnalysis
from intelligence.test_engine.models import TestAnalysis
from intelligence.test_engine.models import TestParseIssue

from .errors import InvalidRepositoryError
from .models import (
    PipelineRequest, PipelineStage, RepositorySummary, ScannedFileInfo, StageResult,
)


MAX_SOURCE_FILE_BYTES = 2_000_000
MAX_SOURCE_TOTAL_BYTES = 30_000_000


class PipelineContext:
    """Mutable typed results shared across stages; AST objects stay internal."""

    def __init__(self, request: PipelineRequest) -> None:
        if not isinstance(request, PipelineRequest):
            raise TypeError("request must be a PipelineRequest")
        self.request = request

        try:
            self.repository_root = Path(request.repository_root).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, ValueError) as error:
            raise InvalidRepositoryError("repository root could not be normalized") from error

        self.repository: RepositorySummary | None = None
        self.scanned_files: list[ScannedFileInfo] = []
        self.sources: dict[str, str] = {}
        self.source_warnings: list[str] = []
        self.source_parse_issues: dict[str, TestParseIssue] = {}
        self.ast_modules: dict[str, ast.Module] = {}

        self.code_intelligence: CodeIntelligence | None = None

        # Function Graph Intelligence state
        self.function_graph: FunctionCodeGraphInfo | None = None
        self.function_graph_analysis: dict[str, object] | None = None

        self.dependency_analysis: DependencyAnalysis | None = None
        self.dependency_graph: DependencyGraph | None = None
        self.impact_analysis: ImpactAnalysis | None = None
        self.risk_analysis: CodeChangeRisk | None = None
        self.bug_analysis: BugAnalysis | None = None
        self.security_analysis: SecurityAnalysis | None = None
        self.test_analysis: TestAnalysis | None = None
        self.execution_result: TestRunResult | None = None
        self.failure_analyses: list[FailureAnalysis] = []

        self._stage_results: dict[PipelineStage, StageResult] = {}

    def set_repository(
        self,
        repository: RepositorySummary,
        files: list[ScannedFileInfo],
    ) -> None:
        if not isinstance(repository, RepositorySummary):
            raise TypeError("repository must be RepositorySummary")
        if any(not isinstance(item, ScannedFileInfo) for item in files):
            raise TypeError("files must contain ScannedFileInfo records")

        self.repository = repository
        self.scanned_files = sorted(files, key=lambda item: item.path)

    def load_python_sources(self) -> dict[str, str]:
        """Read bounded UTF-8 Python files from the scan, rejecting escaping links."""
        if self.repository is None:
            raise RuntimeError("repository scan is required before source loading")

        sources: dict[str, str] = {}
        total_bytes = 0
        warnings: list[str] = []

        for item in self.scanned_files:
            if item.extension != ".py":
                continue

            try:
                path = (self.repository_root / item.path).resolve(strict=True)
                path.relative_to(self.repository_root)
                size = path.stat().st_size

                if not path.is_file():
                    continue
                if size > MAX_SOURCE_FILE_BYTES:
                    warnings.append(
                        f"Source file exceeds per-file analysis limit: {item.path}"
                    )
                    continue
                if total_bytes + size > MAX_SOURCE_TOTAL_BYTES:
                    warnings.append(
                        "Repository Python source limit reached; remaining source files were skipped."
                    )
                    break

                source = path.read_text(encoding="utf-8")

            except ValueError:
                warnings.append(
                    f"Source path escapes repository and was skipped: {item.path}"
                )
                continue
            except (OSError, UnicodeError):
                warnings.append(f"Source file could not be read: {item.path}")
                continue

            sources[item.path] = source
            total_bytes += size

        self.sources = dict(sorted(sources.items()))
        self.source_warnings = sorted(set(warnings))
        return self.sources

    def set_ast(
        self,
        modules: dict[str, ast.Module],
        intelligence: CodeIntelligence,
        parse_issues: dict[str, TestParseIssue] | None = None,
    ) -> None:
        if not isinstance(modules, dict) or any(
            not isinstance(key, str) or not isinstance(value, ast.Module)
            for key, value in modules.items()
        ):
            raise TypeError("modules must map relative paths to ast.Module values")

        if not isinstance(intelligence, CodeIntelligence):
            raise TypeError("intelligence must be CodeIntelligence")

        self.ast_modules = dict(sorted(modules.items()))
        self.code_intelligence = intelligence
        self.source_parse_issues = dict(sorted((parse_issues or {}).items()))

    def set_function_graph(
        self,
        graph: FunctionCodeGraphInfo,
        analysis: dict[str, object],
    ) -> None:
        if not isinstance(graph, FunctionCodeGraphInfo):
            raise TypeError("graph must be FunctionCodeGraphInfo")
        if not isinstance(analysis, dict):
            raise TypeError("analysis must be a dictionary")

        self.function_graph = graph
        self.function_graph_analysis = analysis

    def set_dependency(
        self,
        analysis: DependencyAnalysis,
        graph: DependencyGraph,
    ) -> None:
        if not isinstance(analysis, DependencyAnalysis) or not isinstance(
            graph, DependencyGraph
        ):
            raise TypeError(
                "dependency state requires DependencyAnalysis and DependencyGraph"
            )

        self.dependency_analysis, self.dependency_graph = analysis, graph

    def set_impact(self, value: ImpactAnalysis) -> None:
        if not isinstance(value, ImpactAnalysis):
            raise TypeError("impact must be ImpactAnalysis")
        self.impact_analysis = value

    def set_risk(self, value: CodeChangeRisk) -> None:
        if not isinstance(value, CodeChangeRisk):
            raise TypeError("risk must be CodeChangeRisk")
        self.risk_analysis = value

    def set_bug(self, value: BugAnalysis) -> None:
        if not isinstance(value, BugAnalysis):
            raise TypeError("bug analysis must be BugAnalysis")
        self.bug_analysis = value

    def set_security(self, value: SecurityAnalysis) -> None:
        if not isinstance(value, SecurityAnalysis):
            raise TypeError("security analysis must be SecurityAnalysis")
        self.security_analysis = value

    def set_test_analysis(self, value: TestAnalysis) -> None:
        if not isinstance(value, TestAnalysis):
            raise TypeError("test analysis must be TestAnalysis")
        self.test_analysis = value

    def set_execution(self, value: TestRunResult) -> None:
        if not isinstance(value, TestRunResult):
            raise TypeError("execution result must be TestRunResult")
        self.execution_result = value

    def set_failure_analyses(self, values: list[FailureAnalysis]) -> None:
        if any(not isinstance(item, FailureAnalysis) for item in values):
            raise TypeError("failure analyses must contain FailureAnalysis values")
        self.failure_analyses = list(values)

    def record_stage(self, result: StageResult) -> None:
        if not isinstance(result, StageResult):
            raise TypeError("result must be a StageResult")
        self._stage_results[result.stage] = result

    def get_stage(self, stage: PipelineStage) -> StageResult | None:
        return self._stage_results.get(stage)

    @property
    def stage_results(self) -> list[StageResult]:
        return [
            self._stage_results[stage]
            for stage in PipelineStage
            if stage in self._stage_results
        ]
