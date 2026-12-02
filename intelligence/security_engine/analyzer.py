"""Source parsing and security-analysis public entry points."""

from __future__ import annotations

import ast
from collections.abc import Mapping

from intelligence.ast_engine.parser import SourceParseError, parse_source

from .detector import SecurityAnalysisError, SecurityDetector
from .models import SecurityAnalysis, SecurityFinding


def analyze_source(
    source: str,
    relative_file_path: str,
    detector: SecurityDetector | None = None,
) -> list[SecurityFinding]:
    """Parse and analyze source statically without importing or executing it."""
    active_detector = _get_detector(detector)
    try:
        module = parse_source(source, file_path=relative_file_path)
    except SourceParseError as error:
        raise SecurityAnalysisError(str(error)) from error
    except (TypeError, ValueError) as error:
        raise SecurityAnalysisError(f"invalid source or file path: {error}") from error
    return active_detector.analyze(module, relative_file_path)


def analyze_module(
    module: ast.Module,
    relative_file_path: str,
    detector: SecurityDetector | None = None,
) -> list[SecurityFinding]:
    """Analyze an existing AST module with the configured security detector."""
    return _get_detector(detector).analyze(module, relative_file_path)


def analyze_sources(
    repository_path: str,
    sources: Mapping[str, str],
    detector: SecurityDetector | None = None,
) -> SecurityAnalysis:
    """Analyze caller-provided path/source pairs without scanning the filesystem."""
    if not isinstance(repository_path, str) or not repository_path.strip():
        raise SecurityAnalysisError("repository_path must be a non-empty string")
    if not isinstance(sources, Mapping) or any(not isinstance(path, str) for path in sources):
        raise SecurityAnalysisError("sources must map relative path strings to source strings")
    active_detector = _get_detector(detector)
    findings = [
        finding
        for path in sorted(sources)
        for finding in analyze_source(sources[path], path, active_detector)
    ]
    findings.sort(key=lambda item: (
        item.relative_file_path, item.line_number, item.column_offset, item.rule_id, item.message
    ))
    return SecurityAnalysis(repository_path=repository_path, findings=findings)


def _get_detector(detector: SecurityDetector | None) -> SecurityDetector:
    if detector is None:
        return SecurityDetector()
    if not isinstance(detector, SecurityDetector):
        raise SecurityAnalysisError("detector must be a SecurityDetector")
    return detector
