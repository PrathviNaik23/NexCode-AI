"""Internal one-pass source index shared by test target and gap analysis."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path

from intelligence.ast_engine.parser import SourceParseError, parse_source

from .collector import TestAnalysisError
from .models import ParseIssueKind, TestParseIssue


@dataclass(frozen=True, slots=True)
class ProjectModule:
    """One parsed project file and its import-style module name."""

    file_path: str
    module_name: str
    module: ast.Module


@dataclass(frozen=True, slots=True)
class ProjectIndex:
    """Parsed project modules indexed by module and repository-relative path."""

    modules: dict[str, ProjectModule]
    file_to_module: dict[str, str]
    parse_issues: tuple[TestParseIssue, ...]
    supplied: bool


def build_project_index(sources: Mapping[str, str] | None) -> ProjectIndex:
    """Parse supplied project sources once; malformed files are recorded and skipped."""
    if sources is None:
        return ProjectIndex({}, {}, (), False)
    if not isinstance(sources, Mapping) or any(
        not isinstance(path, str) or not isinstance(source, str)
        for path, source in sources.items()
    ):
        raise TestAnalysisError("project_sources must map relative paths to source strings")
    modules: dict[str, ProjectModule] = {}
    file_to_module: dict[str, str] = {}
    issues: list[TestParseIssue] = []
    for path in sorted(sources):
        _validate_relative_path(path)
        try:
            parsed = parse_source(sources[path], file_path=path)
        except SourceParseError as error:
            issues.append(TestParseIssue(
                file_path=path,
                kind=ParseIssueKind.PROJECT_PARSE_ERROR,
                message=str(error),
                line_number=error.line_number,
            ))
            continue
        module_name = module_name_from_path(path)
        if module_name in modules:
            raise TestAnalysisError(f"duplicate project module name: {module_name}")
        project_module = ProjectModule(path, module_name, parsed)
        modules[module_name] = project_module
        file_to_module[path] = module_name
    return ProjectIndex(modules, file_to_module, tuple(issues), True)


def module_name_from_path(file_path: str) -> str:
    """Convert a repository-relative Python path to a stable import-style name."""
    path = Path(file_path)
    if path.suffix == ".py":
        parts = list(path.with_suffix("").parts)
    else:
        parts = list(path.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(part.replace("-", "_") for part in parts) or "__init__"


def _validate_relative_path(file_path: str) -> None:
    if not file_path or "\\" in file_path:
        raise TestAnalysisError("source file paths must be non-empty POSIX relative paths")
    path = Path(file_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in file_path.split("/")):
        raise TestAnalysisError("source file paths must be normalized and relative")
