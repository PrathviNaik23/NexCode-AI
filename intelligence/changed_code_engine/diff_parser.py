"""Strict Git unified diff and GitHub PullRequestFile patch parser."""
from __future__ import annotations

import codecs
import re
from collections.abc import Sequence

from github.pull_requests import PullRequestFile
from intelligence.repair_engine.models import validate_relative_path

from .models import (
    ChangedCodeError,
    ChangedCodeLimitError,
    ChangedCodeLimits,
    ChangedCodeSecurityError,
    DiffHunk,
    FileChangeStatus,
    ParsedFileDiff,
    PatchCompleteness,
)

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:[ \t](.*))?$"
)
_BINARY_DIFFER_RE = re.compile(r"^Binary files .+ and .+ differ$")

_PR_STATUS_MAP: dict[str, FileChangeStatus] = {
    "added": FileChangeStatus.ADDED,
    "modified": FileChangeStatus.MODIFIED,
    "changed": FileChangeStatus.MODIFIED,
    "removed": FileChangeStatus.DELETED,
    "deleted": FileChangeStatus.DELETED,
    "renamed": FileChangeStatus.RENAMED,
    "copied": FileChangeStatus.COPIED,
}

_ALLOWED_FILE_HEADERS = (
    "index ",
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "copy from ",
    "copy to ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "dissimilarity index ",
    "--- ",
    "+++ ",
)


class DiffParseError(ChangedCodeError):
    """Raised when diff input has invalid types, duplicate files, or unreadable headers."""


def _validate_repo_path(value: str | None, *, optional: bool = False) -> str | None:
    try:
        return validate_relative_path(value, optional=optional)
    except ValueError as error:
        raise ChangedCodeSecurityError(f"unsafe repository path: {error}") from error


def _merge_line_ranges(lines: Sequence[int]) -> list[tuple[int, int]]:
    if not lines:
        return []
    ordered = sorted(set(lines))
    ranges: list[tuple[int, int]] = []
    start = end = ordered[0]
    for line in ordered[1:]:
        if line == end + 1:
            end = line
        else:
            ranges.append((start, end))
            start = end = line
    ranges.append((start, end))
    return ranges


def _unescape_git_quoted(token: str) -> str:
    if not (len(token) >= 2 and token[0] == '"' and token[-1] == '"'):
        return token
    raw = token[1:-1]
    try:
        return codecs.escape_decode(raw.encode("ascii"))[0].decode("utf-8")
    except (UnicodeError, ValueError) as error:
        raise DiffParseError("malformed quoted path in diff header") from error


def _strip_git_prefix(raw_path: str, prefix: str) -> str | None:
    token = raw_path.strip()
    if "\t" in token:
        token = token.split("\t", 1)[0]
    token = _unescape_git_quoted(token)
    if token == "/dev/null":
        return None
    if token.startswith(prefix):
        return token[len(prefix):]
    return token


def _parse_diff_git_paths(line: str) -> tuple[str | None, str | None]:
    rest = line[len("diff --git "):].strip()
    if not rest:
        raise DiffParseError("malformed diff --git header")
    if rest.startswith('"'):
        parts: list[str] = []
        idx = 0
        while idx < len(rest) and len(parts) < 2:
            while idx < len(rest) and rest[idx] == " ":
                idx += 1
            if idx >= len(rest):
                break
            if rest[idx] == '"':
                end = idx + 1
                escaped = False
                while end < len(rest):
                    ch = rest[end]
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        break
                    end += 1
                if end >= len(rest) or rest[end] != '"':
                    raise DiffParseError("unterminated quoted path in diff --git header")
                parts.append(_unescape_git_quoted(rest[idx:end + 1]))
                idx = end + 1
            else:
                next_space = rest.find(" ", idx)
                if next_space == -1:
                    parts.append(rest[idx:])
                    idx = len(rest)
                else:
                    parts.append(rest[idx:next_space])
                    idx = next_space + 1
        if len(parts) != 2:
            raise DiffParseError("malformed diff --git header")
        old_raw, new_raw = parts
    else:
        marker = " b/"
        if marker in rest:
            split_at = rest.find(marker)
            old_raw = rest[:split_at]
            new_raw = rest[split_at + 1:]
        else:
            tokens = rest.split(" ")
            if len(tokens) != 2:
                raise DiffParseError("malformed diff --git header")
            old_raw, new_raw = tokens
    old_path = old_raw[2:] if old_raw.startswith("a/") else old_raw
    new_path = new_raw[2:] if new_raw.startswith("b/") else new_raw
    return old_path or None, new_path or None


def parse_pull_request_file(
    pr_file: PullRequestFile,
    *,
    limits: ChangedCodeLimits | None = None,
) -> ParsedFileDiff:
    """Parse one GitHub ``PullRequestFile`` into a validated ``ParsedFileDiff``."""
    if not isinstance(pr_file, PullRequestFile):
        raise DiffParseError("pr_file must be a PullRequestFile")
    status = _PR_STATUS_MAP.get(pr_file.status)
    if status is None:
        raise DiffParseError(f"unsupported pull request file status: {pr_file.status!r}")
    return parse_file_patch(
        file_path=pr_file.filename,
        patch=pr_file.patch,
        status=status,
        previous_file_path=pr_file.previous_filename,
        limits=limits,
    )


def parse_file_patch(
    *,
    file_path: str,
    patch: str | None,
    status: FileChangeStatus,
    previous_file_path: str | None = None,
    limits: ChangedCodeLimits | None = None,
    pure_header_only: bool = False,
) -> ParsedFileDiff:
    """Parse a single file's unified diff body with strict bounds and diagnostics."""
    active_limits = limits or ChangedCodeLimits()
    if not isinstance(active_limits, ChangedCodeLimits):
        raise DiffParseError("limits must be a ChangedCodeLimits instance")
    safe_path = _validate_repo_path(file_path)
    assert safe_path is not None
    safe_prev = _validate_repo_path(previous_file_path, optional=True)

    if patch is None or not patch.strip():
        if pure_header_only and status in {FileChangeStatus.ADDED, FileChangeStatus.DELETED, FileChangeStatus.RENAMED, FileChangeStatus.COPIED}:
            return ParsedFileDiff(
                file_path=safe_path,
                previous_file_path=safe_prev,
                status=status,
                patch_completeness=PatchCompleteness.COMPLETE,
            )
        return ParsedFileDiff(
            file_path=safe_path,
            previous_file_path=safe_prev,
            status=status,
            patch_completeness=PatchCompleteness.MISSING,
            diagnostics=["patch text is missing or omitted"],
        )

    if not isinstance(patch, str):
        raise DiffParseError("patch must be a string or None")

    patch_bytes = len(patch.encode("utf-8"))
    if patch_bytes > active_limits.max_patch_bytes:
        return ParsedFileDiff(
            file_path=safe_path,
            previous_file_path=safe_prev,
            status=status,
            patch_completeness=PatchCompleteness.TRUNCATED,
            diagnostics=[
                f"patch size ({patch_bytes} bytes) exceeds limit ({active_limits.max_patch_bytes} bytes)"
            ],
        )

    lines = patch.splitlines()
    if len(lines) > active_limits.max_diff_lines_per_file:
        return ParsedFileDiff(
            file_path=safe_path,
            previous_file_path=safe_prev,
            status=status,
            patch_completeness=PatchCompleteness.TRUNCATED,
            diagnostics=[
                f"patch line count ({len(lines)}) exceeds limit ({active_limits.max_diff_lines_per_file})"
            ],
        )

    for line in lines:
        if line == "GIT binary patch" or _BINARY_DIFFER_RE.match(line):
            return ParsedFileDiff(
                file_path=safe_path,
                previous_file_path=safe_prev,
                status=status,
                patch_completeness=PatchCompleteness.BINARY,
                is_binary=True,
                diagnostics=["binary file diff is not supported for AST analysis"],
            )

    hunks: list[DiffHunk] = []
    diagnostics: list[str] = []
    malformed = False
    truncated = False

    current_header: str | None = None
    old_start = old_count = new_start = new_count = 0
    old_line = new_line = old_seen = new_seen = 0
    context_symbol: str | None = None
    hunk_added: list[int] = []
    hunk_deleted: list[int] = []
    hunk_context: list[int] = []
    hunk_anchors: list[int] = []
    no_newline = False

    def finalize_hunk() -> None:
        nonlocal current_header, truncated, malformed
        if current_header is None:
            return
        hunk_truncated = old_seen < old_count or new_seen < new_count
        if hunk_truncated:
            truncated = True
            diagnostics.append(
                f"hunk {current_header!r} ended early (expected -{old_count}/+{new_count}, saw -{old_seen}/+{new_seen})"
            )
        if old_seen > old_count or new_seen > new_count:
            malformed = True
            diagnostics.append(
                f"hunk {current_header!r} exceeded declared line counts (expected -{old_count}/+{new_count}, saw -{old_seen}/+{new_seen})"
            )
        hunks.append(
            DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=current_header,
                context_symbol=context_symbol,
                added_lines=sorted(set(hunk_added)),
                deleted_lines=sorted(set(hunk_deleted)),
                context_lines=sorted(set(hunk_context)),
                deletion_anchors=sorted(set(hunk_anchors)),
                no_newline_at_eof=no_newline,
                truncated=hunk_truncated,
            )
        )
        current_header = None

    for line in lines:
        if line.startswith("@@"):
            match = _HUNK_HEADER_RE.match(line)
            if not match:
                malformed = True
                diagnostics.append(f"malformed hunk header: {line!r}")
                finalize_hunk()
                break
            finalize_hunk()
            if len(hunks) >= active_limits.max_hunks_per_file:
                truncated = True
                diagnostics.append(
                    f"hunk count exceeds limit ({active_limits.max_hunks_per_file})"
                )
                break
            old_start = int(match.group(1))
            old_count = 1 if match.group(2) is None else int(match.group(2))
            new_start = int(match.group(3))
            new_count = 1 if match.group(4) is None else int(match.group(4))
            raw_ctx = match.group(5)
            context_symbol = raw_ctx.strip() if raw_ctx and raw_ctx.strip() else None
            current_header = line
            old_line = old_start if old_start > 0 else 1
            new_line = new_start if new_start > 0 else 1
            old_seen = 0
            new_seen = 0
            hunk_added = []
            hunk_deleted = []
            hunk_context = []
            hunk_anchors = []
            no_newline = False
            continue

        if current_header is None:
            if not line or line.startswith(_ALLOWED_FILE_HEADERS):
                continue
            malformed = True
            diagnostics.append(f"unexpected line outside diff hunk: {line!r}")
            break

        if line.startswith("\\ No newline at end of file"):
            no_newline = True
            continue

        if line.startswith("+"):
            new_seen += 1
            if new_seen > new_count:
                malformed = True
                diagnostics.append(f"unexpected added line beyond hunk count in {current_header!r}")
                break
            hunk_added.append(new_line)
            new_line += 1
            continue

        if line.startswith("-"):
            old_seen += 1
            if old_seen > old_count:
                malformed = True
                diagnostics.append(f"unexpected deleted line beyond hunk count in {current_header!r}")
                break
            hunk_deleted.append(old_line)
            if new_count > 0:
                hunk_anchors.append(max(1, new_line))
            old_line += 1
            continue

        if line.startswith(" ") or (line == "" and (old_seen < old_count or new_seen < new_count)):
            old_seen += 1
            new_seen += 1
            if old_seen > old_count or new_seen > new_count:
                malformed = True
                diagnostics.append(f"unexpected context line beyond hunk count in {current_header!r}")
                break
            hunk_context.append(new_line)
            old_line += 1
            new_line += 1
            continue

        malformed = True
        diagnostics.append(f"invalid hunk body line prefix: {line!r}")
        break

    finalize_hunk()

    if not hunks and not malformed and not truncated:
        if pure_header_only:
            completeness = PatchCompleteness.COMPLETE
        else:
            malformed = True
            diagnostics.append("patch contains no unified diff hunks")
            completeness = PatchCompleteness.MALFORMED
    elif malformed:
        completeness = PatchCompleteness.MALFORMED
    elif truncated:
        completeness = PatchCompleteness.TRUNCATED
    else:
        completeness = PatchCompleteness.COMPLETE

    all_added = sorted({line for hunk in hunks for line in hunk.added_lines})
    all_deleted = sorted({line for hunk in hunks for line in hunk.deleted_lines})
    all_anchors = sorted({line for hunk in hunks for line in hunk.deletion_anchors})

    return ParsedFileDiff(
        file_path=safe_path,
        previous_file_path=safe_prev,
        status=status,
        patch_completeness=completeness,
        is_binary=False,
        hunks=hunks,
        added_lines=all_added,
        deleted_lines=all_deleted,
        deletion_anchors=all_anchors,
        modified_line_ranges=_merge_line_ranges(all_added),
        old_line_ranges=_merge_line_ranges(all_deleted),
        diagnostics=sorted(set(diagnostics)),
    )


def parse_unified_diff(
    diff_text: str,
    *,
    limits: ChangedCodeLimits | None = None,
) -> list[ParsedFileDiff]:
    """Parse a multi-file or single-file ``git diff`` unified diff into sorted records."""
    if not isinstance(diff_text, str):
        raise DiffParseError("diff_text must be a string")
    active_limits = limits or ChangedCodeLimits()
    if not isinstance(active_limits, ChangedCodeLimits):
        raise DiffParseError("limits must be a ChangedCodeLimits instance")

    total_bytes = len(diff_text.encode("utf-8"))
    if total_bytes > active_limits.max_total_patch_bytes:
        raise ChangedCodeLimitError(
            f"total diff size ({total_bytes} bytes) exceeds limit ({active_limits.max_total_patch_bytes} bytes)"
        )

    if not diff_text.strip():
        return []

    raw_lines = diff_text.splitlines()
    sections: list[list[str]] = []
    current: list[str] = []

    for line in raw_lines:
        if line.startswith("diff --git "):
            if current:
                sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)

    if not sections[0][0].startswith("diff --git "):
        # Single-file diff without a leading `diff --git` header.
        if len(sections) > 1:
            raise DiffParseError("unexpected content before first diff --git header")
        if not any(line.startswith("--- ") for line in sections[0]):
            raise DiffParseError("diff_text is not a valid unified diff")

    if len(sections) > active_limits.max_files:
        raise ChangedCodeLimitError(
            f"diff file count ({len(sections)}) exceeds limit ({active_limits.max_files})"
        )

    parsed_files: list[ParsedFileDiff] = []
    seen_paths: set[str] = set()
    for section in sections:
        parsed = _parse_git_section(section, active_limits)
        if parsed.file_path in seen_paths:
            raise DiffParseError(f"duplicate diff entry for file: {parsed.file_path}")
        seen_paths.add(parsed.file_path)
        parsed_files.append(parsed)

    parsed_files.sort(key=lambda item: item.file_path)
    return parsed_files


def _parse_git_section(
    section_lines: list[str],
    limits: ChangedCodeLimits,
) -> ParsedFileDiff:
    header_old: str | None = None
    header_new: str | None = None
    if section_lines[0].startswith("diff --git "):
        header_old, header_new = _parse_diff_git_paths(section_lines[0])
        body_lines = section_lines[1:]
    else:
        body_lines = section_lines

    status = FileChangeStatus.MODIFIED
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    minus_path: str | None = None
    plus_path: str | None = None
    has_hunk_or_binary = False
    has_header_metadata = False

    patch_body_start = len(body_lines)
    for idx, line in enumerate(body_lines):
        if line.startswith("@@") or line == "GIT binary patch" or _BINARY_DIFFER_RE.match(line):
            has_hunk_or_binary = True
            patch_body_start = idx
            break
        if line.startswith("new file mode "):
            status = FileChangeStatus.ADDED
            has_header_metadata = True
        elif line.startswith("deleted file mode "):
            status = FileChangeStatus.DELETED
            has_header_metadata = True
        elif line.startswith("rename from "):
            rename_from = _unescape_git_quoted(line[len("rename from "):].strip())
            status = FileChangeStatus.RENAMED
            has_header_metadata = True
        elif line.startswith("rename to "):
            rename_to = _unescape_git_quoted(line[len("rename to "):].strip())
            status = FileChangeStatus.RENAMED
            has_header_metadata = True
        elif line.startswith("copy from "):
            copy_from = _unescape_git_quoted(line[len("copy from "):].strip())
            status = FileChangeStatus.COPIED
            has_header_metadata = True
        elif line.startswith("copy to "):
            copy_to = _unescape_git_quoted(line[len("copy to "):].strip())
            status = FileChangeStatus.COPIED
            has_header_metadata = True
        elif line.startswith("--- "):
            minus_path = _strip_git_prefix(line[4:], "a/")
            has_header_metadata = True
        elif line.startswith("+++ "):
            plus_path = _strip_git_prefix(line[4:], "b/")
            has_header_metadata = True
        elif line.startswith(("index ", "old mode ", "new mode ", "similarity index ", "dissimilarity index ")):
            has_header_metadata = True

    if minus_path is None and plus_path is not None and status is FileChangeStatus.MODIFIED:
        status = FileChangeStatus.ADDED
    elif plus_path is None and minus_path is not None and status is FileChangeStatus.MODIFIED:
        status = FileChangeStatus.DELETED

    target_path = rename_to or copy_to or plus_path or header_new or minus_path or header_old
    previous_path: str | None = None
    if status in {FileChangeStatus.RENAMED, FileChangeStatus.COPIED}:
        previous_path = rename_from or copy_from or minus_path or header_old
        if previous_path == target_path:
            previous_path = None

    if not target_path:
        raise DiffParseError("could not determine target file path from unified diff")

    patch_slice = "\n".join(body_lines[patch_body_start:]) if has_hunk_or_binary else ""
    pure_header_only = (
        not has_hunk_or_binary
        and has_header_metadata
        and status in {FileChangeStatus.ADDED, FileChangeStatus.DELETED, FileChangeStatus.RENAMED, FileChangeStatus.COPIED}
        and all(
            not line or line.startswith(_ALLOWED_FILE_HEADERS)
            for line in body_lines
        )
    )
    if not has_hunk_or_binary and not pure_header_only and body_lines:
        # Preserve malformed lines so parse_file_patch reports MALFORMED cleanly.
        patch_slice = "\n".join(body_lines)

    return parse_file_patch(
        file_path=target_path,
        patch=patch_slice if (patch_slice or not pure_header_only) else None,
        status=status,
        previous_file_path=previous_path,
        limits=limits,
        pure_header_only=pure_header_only,
    )
