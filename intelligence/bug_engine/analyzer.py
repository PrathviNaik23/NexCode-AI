"""Source parsing and static bug analysis entry points."""

from __future__ import annotations

import ast
from collections.abc import Mapping

from intelligence.ast_engine.parser import SourceParseError, parse_source

from .detector import BugAnalysisError, BugDetector
from .models import BugAnalysis, BugFinding


def analyze_source(
    source: str,
    relative_file_path: str,
    detector: BugDetector | None = None,
) -> list[BugFinding]:
    """Parse and analyze Python source without importing or executing it."""
    active_detector = _detector_or_default(detector)
    try:
        module = parse_source(source, file_path=relative_file_path)
    except SourceParseError as error:
        raise BugAnalysisError(str(error)) from error
    except (TypeError, ValueError) as error:
        raise BugAnalysisError(f"invalid Python source or file path: {error}") from error
    return active_detector.analyze(module, relative_file_path)


def analyze_module(
    module: ast.Module,
    relative_file_path: str,
    detector: BugDetector | None = None,
) -> list[BugFinding]:
    """Analyze an already parsed AST module."""
    return _detector_or_default(detector).analyze(module, relative_file_path)


def analyze_sources(
    repository_path: str,
    sources: Mapping[str, str],
    detector: BugDetector | None = None,
) -> BugAnalysis:
    """Analyze caller-supplied path/source pairs without scanning the filesystem."""
    if not isinstance(repository_path, str) or not repository_path.strip():
        raise BugAnalysisError("repository_path must be a non-empty string")
    if not isinstance(sources, Mapping):
        raise BugAnalysisError("sources must map relative file paths to source strings")
    if any(not isinstance(path, str) for path in sources):
        raise BugAnalysisError("source mapping keys must be relative path strings")
    active_detector = _detector_or_default(detector)
    findings = [
        finding
        for relative_path in sorted(sources)
        for finding in analyze_source(sources[relative_path], relative_path, active_detector)
    ]
    findings.sort(key=lambda item: (
        item.relative_file_path,
        item.line_number,
        item.column_offset,
        item.rule_id,
        item.message,
    ))
    return BugAnalysis(repository_path=repository_path, findings=findings)


def _detector_or_default(detector: BugDetector | None) -> BugDetector:
    if detector is None:
        return BugDetector()
    if not isinstance(detector, BugDetector):
        raise BugAnalysisError("detector must be a BugDetector")
    return detector
