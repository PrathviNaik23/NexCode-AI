"""Deterministic changed-code analysis integrating diff, AST, dependency, impact, and test engines."""
from __future__ import annotations

import ast
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from github.pull_requests import PullRequest, PullRequestFile
from intelligence.ast_engine.analyzer import analyze_module as analyze_ast_module
from intelligence.ast_engine.models import ModuleInfo
from intelligence.ast_engine.parser import SourceParseError, parse_source
from intelligence.dependency_engine import DependencyGraph, analyze_dependencies
from intelligence.dependency_engine.models import DependencyInfo, DependencyKind
from intelligence.impact_engine import ImpactAnalysisError, analyze_file_impact
from intelligence.impact_engine.models import ImpactAnalysis
from intelligence.repair_engine.models import validate_relative_path
from intelligence.test_engine.analyzer import analyze_test_sources
from intelligence.test_engine.collector import TestAnalysisError
from intelligence.test_engine.models import (
    ParseIssueKind,
    RelevanceScoreComponent,
    TestCaseInfo,
    TestParseIssue,
    TestRelevanceInfo,
    TestRelevanceReason,
    TestTarget,
)
from intelligence.test_engine.project import build_project_index_from_modules, module_name_from_path
from intelligence.test_engine.relevance import find_relevant_tests

from .diff_parser import parse_pull_request_file, parse_unified_diff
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
    FileChangeStatus,
    FileImpactSummary,
    FileSymbolAnalysis,
    ParsedFileDiff,
    PatchCompleteness,
)
from .symbol_analyzer import analyze_file_symbols

_IGNORED_DIRECTORIES = frozenset({
    ".git",
    ".hg",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    ".vscode",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "venv",
    "vendor",
})

_PYTHON_SUFFIXES = (".py", ".pyi")

_STATIC_LIMITATIONS = [
    "Changed-code analysis is strictly static; repository code is never imported or executed and no network requests are made.",
    "Dynamic imports, monkeypatching, runtime callbacks, and external callers may not appear in dependency or test-relevance results.",
    "Non-Python files are recorded in completeness counts without AST symbol or dependency-impact analysis.",
]


class _SymlinkSkippedError(ChangedCodeSecurityError):
    pass


class _SourceTooLargeError(ChangedCodeLimitError):
    pass


class _UnreadableSourceError(ChangedCodeError):
    pass


def analyze_pull_request_changes(
    files: Sequence[PullRequestFile] | None = None,
    *,
    pull_request: PullRequest | None = None,
    diff_text: str | None = None,
    repository_root: str | Path | None = None,
    file_sources: Mapping[str, str] | None = None,
    base_sources: Mapping[str, str] | None = None,
    test_sources: Mapping[str, str] | None = None,
    limits: ChangedCodeLimits | None = None,
) -> ChangedCodeAnalysis:
    """Analyze pull request diffs or unified diffs statically across AST, impact, and test relevance.

    Never executes repository code and never performs network requests.
    """
    active_limits = limits or ChangedCodeLimits()
    if not isinstance(active_limits, ChangedCodeLimits):
        raise ChangedCodeError("limits must be a ChangedCodeLimits instance")
    if pull_request is not None and not isinstance(pull_request, PullRequest):
        raise ChangedCodeError("pull_request must be a PullRequest")
    if files is None and diff_text is None:
        raise ChangedCodeError("either files or diff_text must be provided")
    if files is not None and diff_text is not None:
        raise ChangedCodeError("provide either files or diff_text, not both")

    root = _resolve_repository_root(repository_root) if repository_root is not None else None

    validated_head_sources = _validate_source_mapping(file_sources, "file_sources", active_limits)
    validated_base_sources = _validate_source_mapping(base_sources, "base_sources", active_limits)
    validated_test_sources = _validate_source_mapping(test_sources, "test_sources", active_limits)

    parsed_diffs = _parse_inputs(files=files, diff_text=diff_text, limits=active_limits)

    warnings: list[AnalysisWarning] = []
    disk_sources: dict[str, str] = {}
    disk_tests: dict[str, str] = {}
    total_disk_bytes = 0

    if root is not None:
        disk_sources, disk_tests, total_disk_bytes = _scan_repository_sources(
            root=root,
            limits=active_limits,
            warnings=warnings,
        )
        # Ensure explicitly changed non-deleted Python files (even inside ignored
        # build/env paths) are loaded safely when present without symlinks.
        for item in parsed_diffs:
            if (
                item.status is FileChangeStatus.DELETED
                or not _is_python_path(item.file_path)
                or item.file_path in disk_sources
                or item.file_path in validated_head_sources
            ):
                continue
            try:
                content, byte_len = _safe_read_repository_file(
                    root,
                    item.file_path,
                    max_bytes=active_limits.max_source_file_bytes,
                    total_remaining=max(0, active_limits.max_total_source_bytes - total_disk_bytes),
                )
            except FileNotFoundError:
                continue
            except _SymlinkSkippedError as error:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SYMLINK_SKIPPED,
                        file_path=item.file_path,
                        message=str(error),
                    )
                )
            except _SourceTooLargeError as error:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SOURCE_TOO_LARGE,
                        file_path=item.file_path,
                        message=str(error),
                    )
                )
            except _UnreadableSourceError as error:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.MISSING_SOURCE,
                        file_path=item.file_path,
                        message=str(error),
                    )
                )
            else:
                total_disk_bytes += byte_len
                if _is_test_path(item.file_path):
                    disk_tests[item.file_path] = content
                disk_sources[item.file_path] = content

    effective_sources = dict(disk_sources)
    effective_sources.update(
        {path: src for path, src in validated_head_sources.items() if _is_python_path(path)}
    )
    if test_sources is not None:
        effective_tests = dict(validated_test_sources)
        for path, src in validated_test_sources.items():
            effective_sources.setdefault(path, src)
    else:
        effective_tests = dict(disk_tests)
        for path, src in validated_head_sources.items():
            if _is_python_path(path) and _is_test_path(path):
                effective_tests[path] = src

    for item in parsed_diffs:
        if item.status is FileChangeStatus.DELETED:
            effective_sources.pop(item.file_path, None)
            effective_tests.pop(item.file_path, None)

    parsed_asts, analyzed_modules, parse_issues = _parse_python_inventory(effective_sources)

    file_reports: list[ChangedFileReport] = []
    all_symbols: list[ChangedSymbol] = []
    symbol_results_by_path: dict[str, FileSymbolAnalysis] = {}

    skipped_non_python = 0
    incomplete_patch_files = 0
    missing_source_files = 0
    syntax_error_files = 0
    analyzed_python_files = 0

    for item in parsed_diffs:
        is_python = _is_python_path(item.file_path)
        file_warnings = list(item.diagnostics)
        _record_patch_warnings(item, warnings)

        if item.patch_completeness in {
            PatchCompleteness.MISSING,
            PatchCompleteness.BINARY,
            PatchCompleteness.TRUNCATED,
            PatchCompleteness.MALFORMED,
        }:
            incomplete_patch_files += 1

        if not is_python:
            skipped_non_python += 1
            if item.patch_completeness is PatchCompleteness.COMPLETE:
                msg = f"non-Python file {item.file_path} skipped for AST and impact analysis"
                file_warnings.append(msg)
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.UNSUPPORTED_LANGUAGE,
                        file_path=item.file_path,
                        message=msg,
                    )
                )
            file_reports.append(
                ChangedFileReport(
                    file_path=item.file_path,
                    previous_file_path=item.previous_file_path,
                    module_name=None,
                    status=item.status,
                    patch_completeness=item.patch_completeness,
                    is_binary=item.is_binary,
                    is_python=False,
                    added_lines=item.added_lines,
                    deleted_lines=item.deleted_lines,
                    changed_symbols=[],
                    analyzed=False,
                    warnings=sorted(set(file_warnings)),
                )
            )
            continue

        head_src = effective_sources.get(item.file_path)
        base_src = validated_base_sources.get(item.file_path)
        if base_src is None and item.previous_file_path:
            base_src = validated_base_sources.get(item.previous_file_path)

        sym_result = analyze_file_symbols(
            item,
            head_source=head_src,
            base_source=base_src,
        )
        symbol_results_by_path[item.file_path] = sym_result
        file_warnings.extend(sym_result.warnings)

        if sym_result.syntax_error is not None:
            syntax_error_files += 1
            warnings.append(
                AnalysisWarning(
                    kind=AnalysisWarningKind.SYNTAX_ERROR,
                    file_path=item.file_path,
                    message=f"syntax error at line {sym_result.syntax_error.line_number or '?'}: {sym_result.syntax_error.message}",
                )
            )
        elif not sym_result.analyzed and item.patch_completeness in {
            PatchCompleteness.COMPLETE,
            PatchCompleteness.TRUNCATED,
        }:
            missing_source_files += 1
            warnings.append(
                AnalysisWarning(
                    kind=AnalysisWarningKind.MISSING_SOURCE,
                    file_path=item.file_path,
                    message=f"Python source unavailable for {item.file_path}",
                )
            )

        if sym_result.analyzed:
            analyzed_python_files += 1
            all_symbols.extend(sym_result.changed_symbols)

        file_reports.append(
            ChangedFileReport(
                file_path=item.file_path,
                previous_file_path=item.previous_file_path,
                module_name=sym_result.module_name,
                status=item.status,
                patch_completeness=item.patch_completeness,
                is_binary=item.is_binary,
                is_python=True,
                added_lines=item.added_lines,
                deleted_lines=item.deleted_lines,
                changed_symbols=sym_result.changed_symbols,
                analyzed=sym_result.analyzed,
                warnings=sorted(set(file_warnings)),
            )
        )

    module_paths = {module.module_name: module.relative_file_path for module in analyzed_modules}
    graph = _build_dependency_graph(
        repository_root=root,
        analyzed_modules=analyzed_modules,
        module_paths=module_paths,
    )

    impact_by_module, direct_impacted, transitive_impacted = _compute_impacts(
        parsed_diffs=parsed_diffs,
        symbol_results=symbol_results_by_path,
        graph=graph,
        module_paths=module_paths,
        warnings=warnings,
    )

    tests_discovered, relevant_tests = _rank_relevant_tests(
        parsed_diffs=parsed_diffs,
        symbol_results=symbol_results_by_path,
        parsed_asts=parsed_asts,
        parse_issues=parse_issues,
        effective_tests=effective_tests,
        impact_by_module=impact_by_module,
        graph=graph,
        module_paths=module_paths,
        repository_root=str(root) if root is not None else "<in-memory>",
        warnings=warnings,
    )

    all_symbols.sort(
        key=lambda item: (
            item.file_path,
            item.line_number,
            item.end_line_number,
            item.kind.value,
            item.qualified_name,
        )
    )
    file_reports.sort(key=lambda item: item.file_path)
    deduped_warnings = sorted(
        {(w.kind, w.file_path, w.message): w for w in warnings}.values(),
        key=lambda w: (w.kind.value, w.file_path or "", w.message),
    )

    completeness_status = _determine_completeness(
        total_files=len(file_reports),
        analyzed_python_files=analyzed_python_files,
        skipped_non_python=skipped_non_python,
        incomplete_patch_files=incomplete_patch_files,
        missing_source_files=missing_source_files,
        syntax_error_files=syntax_error_files,
    )

    completeness = CompletenessReport(
        status=completeness_status,
        total_files=len(file_reports),
        analyzed_python_files=analyzed_python_files,
        skipped_non_python_files=skipped_non_python,
        incomplete_patch_files=incomplete_patch_files,
        missing_source_files=missing_source_files,
        syntax_error_files=syntax_error_files,
        tests_discovered=tests_discovered,
        relevant_tests_found=len(relevant_tests),
        warnings_count=len(deduped_warnings),
    )

    return ChangedCodeAnalysis(
        repository_root=str(root) if root is not None else None,
        pull_request_number=pull_request.number if pull_request is not None else None,
        head_sha=pull_request.head_sha if pull_request is not None else None,
        base_sha=pull_request.base_sha if pull_request is not None else None,
        changed_files=file_reports,
        changed_symbols=all_symbols,
        impact_by_module=impact_by_module,
        direct_impacted_modules=direct_impacted,
        transitive_impacted_modules=transitive_impacted,
        dependency_graph=graph.to_model() if analyzed_modules else None,
        relevant_tests=relevant_tests,
        completeness=completeness,
        warnings=deduped_warnings,
        limitations=list(_STATIC_LIMITATIONS),
    )


def _resolve_repository_root(repository_root: str | Path) -> Path:
    if not isinstance(repository_root, (str, Path)):
        raise ChangedCodeError("repository_root must be a string or Path")
    if isinstance(repository_root, str) and not repository_root.strip():
        raise ChangedCodeError("repository_root cannot be blank")
    try:
        raw = Path(repository_root).expanduser()
        if raw.is_symlink():
            raise ChangedCodeSecurityError("repository_root cannot be a symbolic link")
        root = raw.resolve(strict=True)
    except ChangedCodeSecurityError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise ChangedCodeError(f"invalid repository_root: {error}") from error
    if not root.is_dir():
        raise ChangedCodeError("repository_root must be an existing directory")
    return root


def _validate_source_mapping(
    sources: Mapping[str, str] | None,
    label: str,
    limits: ChangedCodeLimits,
) -> dict[str, str]:
    if sources is None:
        return {}
    if not isinstance(sources, Mapping):
        raise ChangedCodeError(f"{label} must be a mapping of relative paths to strings")
    if len(sources) > limits.max_files:
        raise ChangedCodeLimitError(
            f"{label} file count ({len(sources)}) exceeds limit ({limits.max_files})"
        )
    validated: dict[str, str] = {}
    total_bytes = 0
    for path, content in sorted(sources.items()):
        if not isinstance(path, str) or not isinstance(content, str):
            raise ChangedCodeError(f"{label} keys and values must be strings")
        try:
            safe_path = validate_relative_path(path)
        except ValueError as error:
            raise ChangedCodeSecurityError(f"unsafe path in {label}: {error}") from error
        assert safe_path is not None
        size = len(content.encode("utf-8"))
        if size > limits.max_source_file_bytes:
            raise ChangedCodeLimitError(
                f"{label} entry {safe_path} ({size} bytes) exceeds per-file limit ({limits.max_source_file_bytes})"
            )
        total_bytes += size
        if total_bytes > limits.max_total_source_bytes:
            raise ChangedCodeLimitError(
                f"{label} total bytes exceed limit ({limits.max_total_source_bytes})"
            )
        validated[safe_path] = content
    return validated


def _parse_inputs(
    *,
    files: Sequence[PullRequestFile] | None,
    diff_text: str | None,
    limits: ChangedCodeLimits,
) -> list[ParsedFileDiff]:
    if diff_text is not None:
        return parse_unified_diff(diff_text, limits=limits)
    assert files is not None
    if isinstance(files, (str, bytes)) or not isinstance(files, Sequence):
        raise ChangedCodeError("files must be a sequence of PullRequestFile objects")
    if len(files) > limits.max_files:
        raise ChangedCodeLimitError(
            f"pull request file count ({len(files)}) exceeds limit ({limits.max_files})"
        )
    total_patch_bytes = 0
    parsed: list[ParsedFileDiff] = []
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, PullRequestFile):
            raise ChangedCodeError("files must contain PullRequestFile objects")
        if item.patch is not None:
            total_patch_bytes += len(item.patch.encode("utf-8"))
            if total_patch_bytes > limits.max_total_patch_bytes:
                raise ChangedCodeLimitError(
                    f"total pull request patch bytes exceed limit ({limits.max_total_patch_bytes})"
                )
        parsed_item = parse_pull_request_file(item, limits=limits)
        if parsed_item.file_path in seen:
            raise ChangedCodeError(f"duplicate file entry in pull request files: {parsed_item.file_path}")
        seen.add(parsed_item.file_path)
        parsed.append(parsed_item)
    parsed.sort(key=lambda entry: entry.file_path)
    return parsed


def _safe_read_repository_file(
    root: Path,
    relative_path: str,
    *,
    max_bytes: int,
    total_remaining: int,
) -> tuple[str, int]:
    try:
        safe = validate_relative_path(relative_path)
    except ValueError as error:
        raise ChangedCodeSecurityError(f"unsafe repository path: {error}") from error
    assert safe is not None

    current = root
    for part in safe.split("/"):
        current = current / part
        if current.is_symlink():
            raise _SymlinkSkippedError(f"symlink skipped: {safe}")

    if not current.exists():
        raise FileNotFoundError(safe)
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as error:
        raise ChangedCodeSecurityError(f"path escapes repository root: {safe}") from error

    try:
        info = os.lstat(current)
    except OSError as error:
        raise _UnreadableSourceError(f"could not stat {safe}: {error}") from error
    if not stat.S_ISREG(info.st_mode):
        raise _UnreadableSourceError(f"non-regular file skipped: {safe}")
    if info.st_size > max_bytes:
        raise _SourceTooLargeError(
            f"source file {safe} ({info.st_size} bytes) exceeds limit ({max_bytes} bytes)"
        )
    if info.st_size > total_remaining:
        raise _SourceTooLargeError(f"repository total source limit exceeded before reading {safe}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(current, flags)
    except OSError as error:
        raise _UnreadableSourceError(f"could not open {safe}: {error}") from error
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise _UnreadableSourceError(f"non-regular file skipped: {safe}")
        chunks: list[bytes] = []
        read_bytes = 0
        limit = min(max_bytes, total_remaining)
        while True:
            block = os.read(fd, min(65536, limit - read_bytes + 1))
            if not block:
                break
            read_bytes += len(block)
            if read_bytes > max_bytes:
                raise _SourceTooLargeError(f"source file {safe} grew beyond {max_bytes} bytes")
            if read_bytes > total_remaining:
                raise _SourceTooLargeError(f"repository total source limit exceeded reading {safe}")
            chunks.append(block)
    finally:
        os.close(fd)

    raw = b"".join(chunks)
    if b"\x00" in raw:
        raise _UnreadableSourceError(f"binary NUL bytes detected in {safe}")
    try:
        return raw.decode("utf-8"), len(raw)
    except UnicodeError as error:
        raise _UnreadableSourceError(f"non-UTF-8 source in {safe}") from error


def _scan_repository_sources(
    *,
    root: Path,
    limits: ChangedCodeLimits,
    warnings: list[AnalysisWarning],
) -> tuple[dict[str, str], dict[str, str], int]:
    sources: dict[str, str] = {}
    tests: dict[str, str] = {}
    total_bytes = 0
    seen_files = 0

    def on_error(_error: OSError) -> None:
        pass

    for directory, dirnames, filenames in os.walk(
        root, topdown=True, onerror=on_error, followlinks=False
    ):
        current_dir = Path(directory)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            candidate_dir = current_dir / name
            if name in _IGNORED_DIRECTORIES:
                continue
            if candidate_dir.is_symlink():
                rel = candidate_dir.relative_to(root).as_posix()
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SYMLINK_SKIPPED,
                        file_path=rel if _safe_or_none(rel) else None,
                        message=f"symlinked directory skipped: {rel}",
                    )
                )
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if not _is_python_path(filename):
                continue
            candidate_file = current_dir / filename
            rel = candidate_file.relative_to(root).as_posix()
            if candidate_file.is_symlink():
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SYMLINK_SKIPPED,
                        file_path=rel if _safe_or_none(rel) else None,
                        message=f"symlinked file skipped: {rel}",
                    )
                )
                continue
            seen_files += 1
            if seen_files > limits.max_files:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SOURCE_TOO_LARGE,
                        message=f"repository file scan limit ({limits.max_files}) reached",
                    )
                )
                return sources, tests, total_bytes
            try:
                content, size = _safe_read_repository_file(
                    root,
                    rel,
                    max_bytes=limits.max_source_file_bytes,
                    total_remaining=max(0, limits.max_total_source_bytes - total_bytes),
                )
            except _SourceTooLargeError as error:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.SOURCE_TOO_LARGE,
                        file_path=rel if _safe_or_none(rel) else None,
                        message=str(error),
                    )
                )
                continue
            except (ChangedCodeSecurityError, _UnreadableSourceError, FileNotFoundError) as error:
                warnings.append(
                    AnalysisWarning(
                        kind=AnalysisWarningKind.MISSING_SOURCE,
                        file_path=rel if _safe_or_none(rel) else None,
                        message=str(error),
                    )
                )
                continue

            total_bytes += size
            sources[rel] = content
            if _is_test_path(rel):
                tests[rel] = content

    return sources, tests, total_bytes


def _safe_or_none(path: str) -> str | None:
    try:
        return validate_relative_path(path)
    except ValueError:
        return None


def _parse_python_inventory(
    sources: Mapping[str, str],
) -> tuple[dict[str, ast.Module], list[ModuleInfo], dict[str, TestParseIssue]]:
    parsed_asts: dict[str, ast.Module] = {}
    analyzed_modules: list[ModuleInfo] = []
    parse_issues: dict[str, TestParseIssue] = {}

    for path in sorted(sources):
        source = sources[path]
        module_name = module_name_from_path(path)
        try:
            ast_mod = parse_source(source, file_path=path)
        except SourceParseError as error:
            kind = ParseIssueKind.PARSE_ERROR if _is_test_path(path) else ParseIssueKind.PROJECT_PARSE_ERROR
            parse_issues[path] = TestParseIssue(
                file_path=path,
                kind=kind,
                message=f"Python syntax error at line {error.line_number or 'unknown'}: {error.message}",
                line_number=error.line_number,
            )
            continue
        parsed_asts[path] = ast_mod
        analyzed_modules.append(analyze_ast_module(ast_mod, path, module_name))

    return parsed_asts, analyzed_modules, parse_issues


def _build_dependency_graph(
    *,
    repository_root: Path | None,
    analyzed_modules: Sequence[ModuleInfo],
    module_paths: Mapping[str, str],
) -> DependencyGraph:
    if repository_root is not None:
        dep_analysis = analyze_dependencies(repository_root, analyzed_modules)
        graph = DependencyGraph(dep_analysis.dependencies, module_file_paths=module_paths)
    else:
        graph = DependencyGraph(module_file_paths=module_paths)

    # Also resolve internal edges across in-memory modules (when repository_root
    # is None or when file_sources supplies modules not present on disk).
    known_modules = set(module_paths)
    for module in analyzed_modules:
        graph.add_node(module.module_name)
        for imp in module.imports:
            for target in _resolve_in_memory_targets(module, imp, known_modules):
                dep = DependencyInfo(
                    source_module=module.module_name,
                    imported_module=target,
                    kind=DependencyKind.INTERNAL,
                    imported_names=[],
                    relative_import_level=imp.relative_level,
                    resolved_target_module=target,
                    resolved_target_file=module_paths[target],
                    line_number=imp.line_number,
                )
                graph.add_dependency(dep)
    return graph


def _resolve_in_memory_targets(
    module: ModuleInfo,
    imp,
    known_modules: set[str],
) -> list[str]:
    if imp.relative_level == 0:
        base = imp.module
    else:
        parts = module.module_name.split(".")
        is_pkg = Path(module.relative_file_path).name == "__init__.py"
        pkg_parts = parts if is_pkg else parts[:-1]
        drop = imp.relative_level - 1
        if not pkg_parts or drop >= len(pkg_parts):
            return []
        if drop:
            pkg_parts = pkg_parts[:-drop]
        prefix = ".".join(pkg_parts)
        base = f"{prefix}.{imp.module}" if imp.module else prefix
    if not base:
        return []
    targets: list[str] = []
    if base in known_modules:
        targets.append(base)
    for item in imp.imported_names:
        candidate = f"{base}.{item.name}"
        if item.name != "*" and candidate in known_modules:
            targets.append(candidate)
    return sorted(set(targets))


def _compute_impacts(
    *,
    parsed_diffs: Sequence[ParsedFileDiff],
    symbol_results: Mapping[str, FileSymbolAnalysis],
    graph: DependencyGraph,
    module_paths: Mapping[str, str],
    warnings: list[AnalysisWarning],
) -> tuple[list[FileImpactSummary], list[str], list[str]]:
    summaries_by_module: dict[str, FileImpactSummary] = {}
    changed_modules: set[str] = set()

    for diff in parsed_diffs:
        if not _is_python_path(diff.file_path):
            continue
        sym = symbol_results.get(diff.file_path)
        module_name = sym.module_name if sym is not None else module_name_from_path(diff.file_path)
        changed_modules.add(module_name)
        try:
            impact = analyze_file_impact(graph, diff.file_path)
        except ImpactAnalysisError:
            warnings.append(
                AnalysisWarning(
                    kind=AnalysisWarningKind.UNKNOWN_IMPACT_MODULE,
                    file_path=diff.file_path,
                    message=f"dependency impact unavailable because {diff.file_path} is absent from the parsed module graph",
                )
            )
            continue
        production_impact = _production_only_impact(impact, module_paths)
        summaries_by_module[production_impact.changed_module] = FileImpactSummary(
            file_path=diff.file_path,
            module_name=production_impact.changed_module,
            impact=production_impact,
        )

    impact_list = [summaries_by_module[name] for name in sorted(summaries_by_module)]
    direct_set = {
        dep.module_name
        for summary in impact_list
        for dep in summary.impact.direct_dependents
        if dep.module_name not in changed_modules
    }
    transitive_set = {
        dep.module_name
        for summary in impact_list
        for dep in summary.impact.transitive_dependents
        if dep.module_name not in changed_modules and dep.module_name not in direct_set
    }
    return impact_list, sorted(direct_set), sorted(transitive_set)


def _is_test_module(module_name: str, module_paths: Mapping[str, str]) -> bool:
    path = module_paths.get(module_name)
    if path is not None:
        return _is_test_path(path)
    parts = module_name.split(".")
    if any(part.lower() in {"test", "tests"} for part in parts[:-1]):
        return True
    last = parts[-1] if parts else ""
    return last.startswith("test_") or last.endswith("_test")


def _production_only_impact(
    impact: ImpactAnalysis,
    module_paths: Mapping[str, str],
) -> ImpactAnalysis:
    """Drop test modules from production impact lists while the graph keeps them."""
    direct = [
        dep
        for dep in impact.direct_dependents
        if not _is_test_module(dep.module_name, module_paths)
    ]
    transitive = [
        dep
        for dep in impact.transitive_dependents
        if not _is_test_module(dep.module_name, module_paths)
    ]
    all_items = sorted((*direct, *transitive), key=lambda item: (item.distance, item.module_name))
    return ImpactAnalysis(
        changed_module=impact.changed_module,
        direct_dependents=direct,
        transitive_dependents=transitive,
        all_impacted_modules=all_items,
    )


def _rank_relevant_tests(
    *,
    parsed_diffs: Sequence[ParsedFileDiff],
    symbol_results: Mapping[str, FileSymbolAnalysis],
    parsed_asts: Mapping[str, ast.Module],
    parse_issues: Mapping[str, TestParseIssue],
    effective_tests: Mapping[str, str],
    impact_by_module: Sequence[FileImpactSummary],
    graph: DependencyGraph,
    module_paths: Mapping[str, str],
    repository_root: str,
    warnings: list[AnalysisWarning],
) -> tuple[int, list[TestRelevanceInfo]]:
    if not effective_tests:
        return 0, []

    project_modules = {
        path: mod for path, mod in parsed_asts.items() if not _is_test_path(path)
    }
    project_issues = tuple(
        issue for path, issue in parse_issues.items() if not _is_test_path(path)
    )
    test_ast_modules = {
        path: parsed_asts[path] for path in effective_tests if path in parsed_asts
    }
    test_issues = {
        path: issue for path, issue in parse_issues.items() if path in effective_tests
    }

    try:
        # Deduplicate module names if e.g. foo.py and foo/__init__.py coexist.
        deduped_modules: dict[str, ast.Module] = {}
        seen_mod_names: set[str] = set()
        for path in sorted(project_modules):
            mod_name = module_name_from_path(path)
            if mod_name in seen_mod_names:
                continue
            seen_mod_names.add(mod_name)
            deduped_modules[path] = project_modules[path]
        project_index = build_project_index_from_modules(
            deduped_modules, parse_issues=project_issues
        )
        test_analysis = analyze_test_sources(
            effective_tests,
            repository_root,
            project_index=project_index,
            parsed_test_modules=test_ast_modules,
            preparsed_issues=test_issues,
            dependency_graph=graph,
        )
    except TestAnalysisError as error:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.TEST_ANALYSIS_ISSUE,
                message=f"test analysis failed: {error}",
            )
        )
        return 0, []

    for issue in test_analysis.parse_issues:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.TEST_ANALYSIS_ISSUE,
                file_path=issue.file_path if _safe_or_none(issue.file_path) else None,
                message=issue.message,
            )
        )

    if not test_analysis.tests:
        return 0, []

    impact_map = {item.module_name: item.impact for item in impact_by_module}
    merged: dict[str, dict[str, object]] = {}

    def accumulate(ranked: Sequence[TestRelevanceInfo]) -> None:
        for entry in ranked:
            bucket = merged.setdefault(
                entry.test_id,
                {"reasons": {}, "targets": {}},
            )
            reasons_map: dict[TestRelevanceReason, RelevanceScoreComponent] = bucket["reasons"]  # type: ignore[assignment]
            targets_map: dict[tuple[str, str, str, str, str], TestTarget] = bucket["targets"]  # type: ignore[assignment]
            for component in entry.score_breakdown:
                reasons_map.setdefault(component.reason, component)
            for target in entry.matched_targets:
                key = (
                    target.module_name,
                    target.function_name or "",
                    target.class_name or "",
                    target.symbol_name or "",
                    target.file_path or "",
                )
                targets_map.setdefault(key, target)

    for diff in parsed_diffs:
        if not _is_python_path(diff.file_path):
            continue
        sym_analysis = symbol_results.get(diff.file_path)
        module_name = (
            sym_analysis.module_name
            if sym_analysis is not None
            else module_name_from_path(diff.file_path)
        )
        impact = impact_map.get(module_name)
        changed_syms = sym_analysis.changed_symbols if sym_analysis is not None else []

        function_names = sorted({
            s.qualified_name
            for s in changed_syms
            if s.kind in {
                ChangedSymbolKind.FUNCTION,
                ChangedSymbolKind.ASYNC_FUNCTION,
                ChangedSymbolKind.METHOD,
                ChangedSymbolKind.ASYNC_METHOD,
                ChangedSymbolKind.NESTED_FUNCTION,
                ChangedSymbolKind.ASYNC_NESTED_FUNCTION,
            }
        })
        class_names = sorted({
            *(s.qualified_name for s in changed_syms if s.kind is ChangedSymbolKind.CLASS),
            *(
                s.parent_name
                for s in changed_syms
                if s.kind in {ChangedSymbolKind.METHOD, ChangedSymbolKind.ASYNC_METHOD}
                and s.parent_name is not None
            ),
        })

        # Module-level signals (IMPORTED_TARGET, DEPENDENCY_TARGET, IMPACTED_MODULE,
        # SAME_MODULE, and module-scoped DIRECT_TARGET when no specific symbol matched).
        if not function_names and not class_names:
            accumulate(
                find_relevant_tests(
                    test_analysis.tests,
                    target_modules=[module_name],
                    impact_analysis=impact,
                    dependency_graph=graph,
                    module_file_paths=module_paths,
                )
            )
            continue

        for fn_name in function_names:
            accumulate(
                find_relevant_tests(
                    test_analysis.tests,
                    target_modules=[module_name],
                    target_function=fn_name,
                    impact_analysis=impact,
                    dependency_graph=graph,
                    module_file_paths=module_paths,
                )
            )
        for cls_name in class_names:
            accumulate(
                find_relevant_tests(
                    test_analysis.tests,
                    target_modules=[module_name],
                    target_class=cls_name,
                    impact_analysis=impact,
                    dependency_graph=graph,
                    module_file_paths=module_paths,
                )
            )

    relevant: list[TestRelevanceInfo] = []
    for test_id, bucket in merged.items():
        reasons_map = bucket["reasons"]  # type: ignore[assignment]
        targets_map = bucket["targets"]  # type: ignore[assignment]
        breakdown = sorted(reasons_map.values(), key=lambda c: c.reason.value)
        reasons = [c.reason for c in breakdown]
        targets = sorted(
            targets_map.values(),
            key=lambda t: (t.module_name, t.function_name or "", t.class_name or "", t.file_path or ""),
        )
        relevant.append(
            TestRelevanceInfo(
                test_id=test_id,
                score=min(100, sum(c.points for c in breakdown)),
                reasons=reasons,
                matched_targets=targets,
                score_breakdown=breakdown,
            )
        )
    relevant.sort(key=lambda item: (-item.score, item.test_id))
    return len(test_analysis.tests), relevant


def _record_patch_warnings(diff: ParsedFileDiff, warnings: list[AnalysisWarning]) -> None:
    if diff.patch_completeness is PatchCompleteness.MISSING:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.MISSING_PATCH,
                file_path=diff.file_path,
                message=f"patch missing for {diff.file_path}",
            )
        )
    elif diff.patch_completeness is PatchCompleteness.BINARY:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.BINARY_FILE,
                file_path=diff.file_path,
                message=f"binary diff skipped for {diff.file_path}",
            )
        )
    elif diff.patch_completeness is PatchCompleteness.TRUNCATED:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.TRUNCATED_PATCH,
                file_path=diff.file_path,
                message=f"patch truncated for {diff.file_path}",
            )
        )
    elif diff.patch_completeness is PatchCompleteness.MALFORMED:
        warnings.append(
            AnalysisWarning(
                kind=AnalysisWarningKind.MALFORMED_PATCH,
                file_path=diff.file_path,
                message=f"malformed patch for {diff.file_path}",
            )
        )


def _determine_completeness(
    *,
    total_files: int,
    analyzed_python_files: int,
    skipped_non_python: int,
    incomplete_patch_files: int,
    missing_source_files: int,
    syntax_error_files: int,
) -> AnalysisCompleteness:
    if total_files == 0:
        return AnalysisCompleteness.UNAVAILABLE
    if analyzed_python_files == 0 and (
        incomplete_patch_files > 0 or missing_source_files > 0 or syntax_error_files > 0
    ):
        return AnalysisCompleteness.UNAVAILABLE
    if (
        skipped_non_python > 0
        or incomplete_patch_files > 0
        or missing_source_files > 0
        or syntax_error_files > 0
    ):
        return AnalysisCompleteness.PARTIAL
    return AnalysisCompleteness.COMPLETE


def _is_python_path(file_path: str) -> bool:
    return file_path.endswith(_PYTHON_SUFFIXES)


def _is_test_path(file_path: str) -> bool:
    parts = PurePosixPath(file_path).parts
    name = PurePosixPath(file_path).name
    return (
        any(part.lower() in {"test", "tests"} for part in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
    )
