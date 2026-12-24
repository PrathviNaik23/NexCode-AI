"""Static changed-code analysis engine for Git diffs and GitHub pull requests."""

from .analyzer import analyze_pull_request_changes
from .diff_parser import DiffParseError, parse_file_patch, parse_pull_request_file, parse_unified_diff
from .models import (
    AnalysisCompleteness,
    AnalysisWarning,
    AnalysisWarningKind,
    ChangedCodeAnalysis,
    ChangedCodeError,
    ChangedCodeLimitError,
    ChangedCodeLimits,
    ChangedCodeSecurityError,
    ChangedFileReport,
    ChangedSymbol,
    ChangedSymbolKind,
    CompletenessReport,
    DiffHunk,
    FileChangeStatus,
    FileImpactSummary,
    FileSymbolAnalysis,
    ParsedFileDiff,
    PatchCompleteness,
)
from .symbol_analyzer import analyze_file_symbols, identify_changed_symbols

__all__ = [
    "AnalysisCompleteness",
    "AnalysisWarning",
    "AnalysisWarningKind",
    "ChangedCodeAnalysis",
    "ChangedCodeError",
    "ChangedCodeLimitError",
    "ChangedCodeLimits",
    "ChangedCodeSecurityError",
    "ChangedFileReport",
    "ChangedSymbol",
    "ChangedSymbolKind",
    "CompletenessReport",
    "DiffHunk",
    "DiffParseError",
    "FileChangeStatus",
    "FileImpactSummary",
    "FileSymbolAnalysis",
    "ParsedFileDiff",
    "PatchCompleteness",
    "analyze_file_symbols",
    "analyze_pull_request_changes",
    "identify_changed_symbols",
    "parse_file_patch",
    "parse_pull_request_file",
    "parse_unified_diff",
]
