"""Read-only validation of structured candidate patches against repository files."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from intelligence.ast_engine.parser import SourceParseError, parse_source
from intelligence.security_engine import SecurityAnalysisError, analyze_module

from .errors import PatchValidationError
from .models import (
    GeneratedPatch, PatchFile, PatchHunk, PatchOperation, PatchValidationResult,
    PatchValidationStatus, RepairActionType, RepairRequest, validate_relative_path,
)

MAX_VALIDATED_FILE_BYTES = 2_000_000


def validate_patch(
    patch: GeneratedPatch,
    request: RepairRequest,
    repository_root: str | Path,
) -> PatchValidationResult:
    """Check allowlisting, containment, original content, and hunk applicability.

    This function only reads files. It does not apply hunks, write files, or execute code.
    """
    if not isinstance(patch, GeneratedPatch) or not isinstance(request, RepairRequest):
        raise PatchValidationError("patch and repair request must use validated models")
    try:
        patch = GeneratedPatch.model_validate_json(patch.model_dump_json(), strict=True)
        request = RepairRequest.model_validate_json(request.model_dump_json(), strict=True)
    except (ValidationError, ValueError, TypeError):
        return _rejected("patch or repair request failed model revalidation")
    if len(patch.model_dump_json().encode("utf-8")) > 200_000:
        return _rejected("patch exceeds validation size limit")
    if patch.plan_id != request.plan.plan_id or patch.diagnosis_id != request.plan.diagnosis_id:
        return _rejected("patch identity does not match the requested repair plan")
    patch_paths = [item.file_path for item in patch.files]
    if patch_paths != sorted(set(patch_paths)):
        return _rejected("patch files must be unique and sorted")
    if patch_paths != request.plan.affected_files:
        return _rejected("patch files must exactly match the plan allowlist")
    actions = {item.file_path: item.action_type for item in request.plan.actions}
    if any(actions.get(item.file_path) is not item.operation for item in patch.files):
        return _rejected("patch operation does not match the planned action")
    try:
        root = Path(repository_root).expanduser().resolve(strict=True)
    except (TypeError, OSError, RuntimeError, ValueError):
        return _rejected("repository root cannot be resolved")
    if not root.is_dir():
        return _rejected("repository root must be a directory")
    fingerprint = hashlib.sha256(str(root).encode("utf-8")).hexdigest()
    if fingerprint != request.plan.repository_fingerprint:
        return _rejected("repository root does not match the analyzed repository")

    validated: list[str] = []
    hashes: dict[str, str] = {}
    for patch_file in patch.files:
        try:
            relative = validate_relative_path(patch_file.file_path)
        except ValueError:
            return _rejected("patch contains an invalid relative path")
        if relative not in request.allowed_files:
            return _rejected("patch path is outside the repair request allowlist")
        target = root.joinpath(*PurePosixPath(relative).parts)
        try:
            _validate_containment(target, root, patch_file.operation)
            if patch_file.operation is RepairActionType.ADD_FILE:
                _validate_new_file(patch_file)
                _validate_python_candidate("", patch_file.new_file_content or "", relative)
                validated.append(relative)
                continue
            original_bytes = target.read_bytes()
            if len(original_bytes) > MAX_VALIDATED_FILE_BYTES:
                return _invalid(f"original file exceeds validation size limit: {relative}")
            if b"\x00" in original_bytes:
                return _invalid(f"binary file is not eligible for patch validation: {relative}")
            original_hash = hashlib.sha256(original_bytes).hexdigest()
            hashes[relative] = original_hash
            if patch_file.expected_original_sha256 and patch_file.expected_original_sha256 != original_hash:
                return _invalid(f"original file hash does not match: {relative}")
            original_text = original_bytes.decode("utf-8")
            if patch_file.expected_original_content is not None and patch_file.expected_original_content != original_text:
                return _invalid(f"expected original content does not match: {relative}")
            if patch_file.operation is RepairActionType.MODIFY_FILE:
                _validate_hunks(original_text, patch_file.hunks, relative)
                candidate_text = _candidate_text(original_text, patch_file.hunks)
                _validate_python_candidate(original_text, candidate_text, relative)
            validated.append(relative)
        except _PatchRejected as error:
            return _rejected(str(error))
        except _PatchInvalid as error:
            return _invalid(str(error))
        except (OSError, UnicodeError):
            return _invalid(f"original file is unreadable or not UTF-8: {relative}")
    return PatchValidationResult(
        status=PatchValidationStatus.VALID,
        validated_files=sorted(validated), original_hashes=dict(sorted(hashes.items())),
    )


class _PatchRejected(Exception):
    pass


class _PatchInvalid(Exception):
    pass


def _validate_containment(target: Path, root: Path, operation: RepairActionType) -> None:
    if operation is RepairActionType.ADD_FILE:
        if os.path.lexists(target):
            raise _PatchInvalid("add_file target already exists")
        parent = target.parent.resolve(strict=True)
        _ensure_inside(parent, root)
        if not parent.is_dir():
            raise _PatchInvalid("add_file parent must be an existing directory")
        return
    if not os.path.lexists(target):
        raise _PatchInvalid("patch target does not exist")
    if target.is_symlink():
        raise _PatchRejected("patch target cannot be a symbolic link")
    resolved = target.resolve(strict=True)
    _ensure_inside(resolved, root)
    if not resolved.is_file():
        raise _PatchInvalid("patch target must be a regular file")


def _ensure_inside(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise _PatchRejected("resolved patch path escapes repository root") from error


def _validate_new_file(patch_file: PatchFile) -> None:
    content = patch_file.new_file_content
    if content is None or "\x00" in content:
        raise _PatchInvalid("new file content must be non-empty UTF-8 text without NUL")
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_VALIDATED_FILE_BYTES:
        raise _PatchInvalid("new file content exceeds validation size limit")


def _candidate_text(original: str, hunks: list[PatchHunk]) -> str:
    """Build proposed text in memory only so static syntax validation can run."""
    lines = original.splitlines(keepends=True)
    for hunk in sorted(hunks, key=lambda item: (item.start_line, item.end_line), reverse=True):
        if hunk.operation is PatchOperation.INSERT:
            index = hunk.start_line - 1
            lines[index:index] = hunk.replacement_text.splitlines(keepends=True)
        else:
            start, end = hunk.start_line - 1, hunk.end_line
            replacement = hunk.replacement_text.splitlines(keepends=True)
            lines[start:end] = replacement
    return "".join(lines)


def _validate_python_candidate(original: str, candidate: str, path: str) -> None:
    if not path.endswith((".py", ".pyi")):
        return
    try:
        candidate_module = parse_source(candidate, file_path=path)
    except SourceParseError:
        raise _PatchInvalid(f"candidate Python syntax is invalid: {path}") from None
    try:
        baseline_module = parse_source(original, file_path=path) if original else None
        baseline = _security_fingerprints(analyze_module(baseline_module, path)) if baseline_module else set()
        proposed = _security_fingerprints(analyze_module(candidate_module, path))
    except SecurityAnalysisError:
        raise _PatchInvalid(f"candidate security analysis failed: {path}") from None
    if proposed - baseline:
        raise _PatchInvalid(f"candidate introduces static security findings: {path}")


def _security_fingerprints(findings) -> set[tuple[str, str, str, str | None]]:
    return {
        (finding.rule_id, finding.message, finding.evidence or "", finding.symbol_name)
        for finding in findings
    }


def _validate_hunks(original: str, hunks: list[PatchHunk], path: str) -> None:
    if not hunks:
        raise _PatchInvalid(f"modify_file has no hunks: {path}")
    lines = original.splitlines(keepends=True)
    occupied: list[tuple[int, int]] = []
    for hunk in sorted(hunks, key=lambda item: (item.start_line, item.end_line, item.operation.value)):
        if hunk.operation is PatchOperation.INSERT:
            position = hunk.start_line - 1
            if position > len(lines):
                raise _PatchInvalid(f"insert line is outside original file: {path}")
            before_lines = hunk.context_before.splitlines(keepends=True)
            after_lines = hunk.context_after.splitlines(keepends=True)
            if before_lines and lines[max(0, position - len(before_lines)):position] != before_lines:
                raise _PatchInvalid(f"insert before-context does not match original file: {path}")
            if after_lines and lines[position:position + len(after_lines)] != after_lines:
                raise _PatchInvalid(f"insert after-context does not match original file: {path}")
            occupied.append((hunk.start_line, hunk.start_line))
            continue
        if hunk.end_line > len(lines):
            raise _PatchInvalid(f"hunk line range is outside original file: {path}")
        actual = "".join(lines[hunk.start_line - 1:hunk.end_line])
        if actual != hunk.expected_text:
            raise _PatchInvalid(f"hunk expected text does not match original file: {path}")
        expected_count = len(hunk.expected_text.splitlines(keepends=True))
        if expected_count != hunk.end_line - hunk.start_line + 1:
            raise _PatchInvalid(f"hunk line range does not match expected text: {path}")
        occupied.append((hunk.start_line, hunk.end_line))
    occupied.sort()
    for previous, current in zip(occupied, occupied[1:]):
        if current[0] <= previous[1]:
            raise _PatchInvalid(f"patch hunks overlap: {path}")


def _rejected(reason: str) -> PatchValidationResult:
    return PatchValidationResult(status=PatchValidationStatus.REJECTED, reasons=[reason])


def _invalid(reason: str) -> PatchValidationResult:
    return PatchValidationResult(status=PatchValidationStatus.INVALID, reasons=[reason])
