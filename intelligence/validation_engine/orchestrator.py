"""Isolated patch validation with explicit test authorization and output controls."""
from __future__ import annotations

import os
import fnmatch
import hmac
import secrets
import stat
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from intelligence.diagnosis_engine.evidence import redact_secrets
from .docker_adapter import run_docker_tests
from intelligence.execution_engine.command import build_execution_command
from intelligence.execution_engine.models import (ExecutionStatus, TestExecutionRequest,
                                                   TestRunResult, TestRunSummary)
from intelligence.repair_engine.models import PatchValidationStatus, validate_relative_path
from intelligence.repair_engine.validator import validate_patch

from .applier import PatchApplicationError, apply_patch
from .comparison import compare_runs
from .models import (ComparisonStatus, PatchApplicationStatus, ValidationReport,
                     ValidationRequest, ValidationStatus, WorkspaceStatus)
from .workspace import (ExclusionError, WorkspaceError, copy_repository, create_directory_at,
                        WorkspaceChangedError, WorkspaceCleanupError, build_tree_manifest,
                        EXCLUSION_POLICY, WorkspaceIdentityError, WorkspaceMetadataError,
                        WorkspaceUnsupportedPlatformError, assert_no_unsupported_metadata,
                        entries_differ, open_directory_fd, open_trusted_directory_fd,
                        ownership_classification, path_is_within, remove_tree_at, require_secure_fs)

def run_tests(config: TestExecutionRequest) -> TestRunResult:
    """Execute validation tests through the restricted Docker adapter.

    Kept as a module-level function so existing validation tests can
    replace it with a controlled test double.
    """
    return run_docker_tests(
        config,
        workspace_root=config.repository_root,
    )


SANDBOX_LIMITATION = (
    "Validation tests execute in Docker containers with network access disabled, a read-only container root "
    "filesystem, a non-root user, all Linux capabilities dropped, no-new-privileges, and configured CPU, memory, "
    "process, timeout, and output limits. Only the disposable validation workspace is bind-mounted, and that "
    "mount is writable so tests can execute. Docker Desktop and the host kernel remain part of the trusted "
    "computing base. Workspace path validation and Docker bind-mount setup are not atomic, so a same-UID "
    "time-of-check/time-of-use race remains possible. Container isolation is defense in depth, not a guarantee "
    "against every container escape or host compromise. The direct pipeline execution path is not covered by "
    "this validation-only Docker sandbox."
)
OUTPUT_LIMITATION = "Opt-in execution output receives best-effort secret redaction; do not treat it as safe for sharing."
SNAPSHOT_LIMITATION = (
    "Source and workspace manifests are compared and observed copy inconsistencies abort validation, but copying "
    "is not an atomic filesystem snapshot. Concurrent changes that begin and end between observations can remain "
    "undetected; filesystem snapshot support or writer coordination is required for a consistent snapshot."
)
TEMP_BASE_LIMITATION = (
    "The temporary base and every ancestor must be owned by root or this process and not writable by other users, "
    "except root-owned sticky directories such as /tmp. Same-UID processes can still relocate these directories."
)
METADATA_LIMITATION = (
    "Repositories and temporary-base paths with ACLs or extended attributes are unsupported and validation is "
    "inconclusive because the engine does not preserve this metadata. This includes SELinux labels "
    "(security.selinux), POSIX ACLs and file capabilities: they are rejected rather than discarded, so a labelled "
    "host reports inconclusive results instead of a verdict."
)
PLATFORM_LIMITATION = (
    "Isolated validation requires POSIX descriptor-relative filesystem operations and is supported on Linux and "
    "macOS only."
)
DETERMINISM_LIMITATION = (
    "One baseline execution and one patched execution are compared; flaky, order-dependent, or "
    "environment-sensitive tests can produce a misleading result because no repeated-execution stability check "
    "is performed."
)
GROUP_LIMITATION = (
    "Copied workspaces inherit the group of the temporary base directory, so group ownership is not reproduced "
    "from the source. File owner permissions still govern execution because every copy is owned by the validating "
    "user, but group-based access differs from the source repository; pass a temporary_base_directory with the "
    "source group for exact ownership equivalence."
)
# Explicit policy for files a test run may create inside the patched workspace.
# Anything else counts as an integrity failure, so a run cannot silently add
# source files, fixtures, or test-discovery configuration after the patch was
# verified. Additions are accepted by name only, never by count or size.
# Bytecode is never accepted: execution sets PYTHONDONTWRITEBYTECODE=1, so any
# new .pyc/.pyo/.pyd (or __pycache__ directory) indicates interference rather
# than a routine test artifact.
_GENERATED_ARTIFACT_DIRECTORIES = frozenset({
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis", "htmlcov",
})
_GENERATED_ARTIFACT_FILES = (".coverage", ".coverage.*", "coverage.xml")
GENERATED_ARTIFACTS_POLICY = (
    "Test-generated additions to the patched workspace are accepted only when they match the documented artifact "
    "policy (.pytest_cache/, .mypy_cache/, .ruff_cache/, .hypothesis/, .coverage*, coverage.xml, htmlcov/); "
    "bytecode is never accepted because execution sets PYTHONDONTWRITEBYTECODE=1, so any new .pyc, .pyo, .pyd or "
    "__pycache__ entry prevents verification. Any other new file, and any modified or deleted recorded file, "
    "also prevents verification."
)


def validate_behavior(request: ValidationRequest) -> ValidationReport:
    """Validate a patch against temporary copies.

    Candidate patches are applied only to temporary repository copies. Test code
    executes with the current user's privileges and can access and modify the
    original repository and other accessible files. Temporary workspace
    isolation is not execution sandboxing. Only trusted repositories should be
    executed until genuine OS or container isolation is implemented. The
    temporary base and all its ancestors must be protected from rename by other
    UIDs; same-UID processes are within the trust boundary.
    """
    try:
        request = ValidationRequest.model_validate_json(request.model_dump_json(), strict=True)
    except (ValidationError, AttributeError, ValueError, TypeError):
        return _report(ValidationStatus.BLOCKED, error="validation request is invalid")
    if request.execute_tests and not request.execution_authorized:
        return _report(ValidationStatus.BLOCKED, error="test execution requires explicit authorization")
    if request.execute_tests and request.execution is None:
        return _report(ValidationStatus.BLOCKED, error="test execution requires an execution configuration")
    report = _report(ValidationStatus.FAILED, error="validation did not produce a report")
    excluded: tuple[str, ...] = ()

    def emit(status: ValidationStatus, **kwargs) -> ValidationReport:
        return _report(status, excluded=excluded, **kwargs)

    temp_root_name: str | None = None
    temp_root_path: Path | None = None
    temp_base: Path | None = None
    root: Path | None = None

    with ExitStack() as descriptors:
        temp_base_fd: int | None = None
        temp_root_fd: int | None = None
        try:
            # Platform capability is established before any repository path is
            # resolved, so an unsupported host is never reported as an invalid
            # repository.
            require_secure_fs()
            root = Path(request.repository_root).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError("repository root must be a directory")
            excluded = _validate_exclusions(request.excluded_directories, root)
            temp_base = _choose_temp_base(request.temporary_base_directory, root)
            temp_base_fd = _open_verified_temp_base(temp_base, root)
            descriptors.callback(os.close, temp_base_fd)
            if request.execution is not None:
                _validate_execution_config(request.execution, root)
        except WorkspaceUnsupportedPlatformError:
            return _report(ValidationStatus.BLOCKED, error=PLATFORM_LIMITATION,
                           limitations=[PLATFORM_LIMITATION])
        except ExclusionError as error:
            return _report(ValidationStatus.BLOCKED, error=str(error),
                           excluded=tuple(request.excluded_directories))
        except WorkspaceMetadataError:
            return _report(ValidationStatus.INCONCLUSIVE,
                           warnings=["ACL or extended-attribute inspection failed or found unsupported metadata"])
        except (OSError, RuntimeError, ValueError, WorkspaceError, ValidationError):
            return _report(ValidationStatus.BLOCKED,
                           error="repository, temporary base, or execution configuration is invalid")

        try:
            patch_validation = validate_patch(request.patch, request.repair_request, root)
        except Exception:
            return _report(ValidationStatus.FAILED, error="patch validation could not complete safely")
        if patch_validation.status is not PatchValidationStatus.VALID:
            return emit(ValidationStatus.BLOCKED, patch_status=PatchApplicationStatus.REJECTED,
                        error="candidate patch failed repair-engine validation", warnings=patch_validation.reasons)
        if any(_is_excluded(item.file_path, excluded) for item in request.patch.files):
            return emit(ValidationStatus.BLOCKED, patch_status=PatchApplicationStatus.REJECTED,
                        error="candidate patch targets a directory excluded from validation")

        try:
            assert temp_base is not None and temp_base_fd is not None and root is not None
            excluded_dirs = frozenset(excluded)
            _verify_open_temp_base(temp_base, temp_base_fd, root)
            try:
                temp_root_name, temp_root_fd = create_directory_at(temp_base_fd, "nexcode-validation-")
            except WorkspaceCleanupError as error:
                temp_root_name = error.created_name
                temp_root_path = temp_base / temp_root_name
                raise
            descriptors.callback(os.close, temp_root_fd)
            temp_root_path = temp_base / temp_root_name
            _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd)

            with ExitStack() as copies:
                base_copy_name, base_copy_fd = create_directory_at(temp_root_fd, "baseline-")
                copies.callback(os.close, base_copy_fd)
                patched_copy_name, patched_copy_fd = create_directory_at(temp_root_fd, "patched-")
                copies.callback(os.close, patched_copy_fd)
                base_copy, patched_copy = temp_root_path / base_copy_name, temp_root_path / patched_copy_name

                base_manifest: tuple[tuple[str, str, int, int, int, str], ...]
                patched_manifest: tuple[tuple[str, str, int, int, int, str], ...]
                source_manifest = build_tree_manifest(root, request.limits, excluded=excluded_dirs)

                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           base_copy, base_copy_fd)
                baseline_files, baseline_bytes, baseline_entries = copy_repository(
                    root, base_copy, request.limits, destination_fd=base_copy_fd, excluded=excluded_dirs)
                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           base_copy, base_copy_fd)
                remaining = request.limits.model_copy(update={
                    "max_total_bytes": request.limits.max_total_bytes - baseline_bytes,
                    "max_files": request.limits.max_files - baseline_files,
                    "max_entries": request.limits.max_entries - baseline_entries,
                })
                if min(remaining.max_total_bytes, remaining.max_files, remaining.max_entries) < 1:
                    raise WorkspaceError("baseline copy leaves insufficient limits for patched copy")
                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           patched_copy, patched_copy_fd)
                copy_repository(root, patched_copy, remaining, destination_fd=patched_copy_fd,
                                excluded=excluded_dirs)
                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           patched_copy, patched_copy_fd)

                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           base_copy, base_copy_fd)
                base_manifest = build_tree_manifest(base_copy, request.limits, source_fd=base_copy_fd,
                                                    excluded=excluded_dirs)
                _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                           patched_copy, patched_copy_fd)
                patched_manifest = build_tree_manifest(patched_copy, request.limits, source_fd=patched_copy_fd,
                                                       excluded=excluded_dirs)
                source_manifest_after = build_tree_manifest(root, request.limits, excluded=excluded_dirs)

                ownership = ownership_classification(source_manifest, base_manifest, patched_manifest)
                if ownership == "foreign":
                    report = emit(
                        ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                        warnings=["repository or workspace entries are owned by another user; ownership "
                                  "equivalence cannot be established, so the copies are not equivalent"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION],
                    )
                elif (entries_differ(source_manifest, source_manifest_after)
                        or entries_differ(source_manifest, base_manifest)
                        or entries_differ(source_manifest, patched_manifest)):
                    report = emit(
                        ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                        warnings=["source or workspace manifest mismatch; copies may reflect different repository "
                                  "states"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION],
                    )
                else:
                    _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                               base_copy, base_copy_fd)
                    _verify_workspace_boundary(temp_base, temp_base_fd, root, temp_root_path, temp_root_fd,
                                               patched_copy, patched_copy_fd)
                    report = _apply_and_validate(
                        request, root, base_copy, patched_copy, patch_validation.original_hashes, base_manifest,
                        base_copy_fd, patched_copy_fd,
                        excluded, GROUP_LIMITATION if ownership == "group" else None,
                    )
        except WorkspaceMetadataError:
            report = emit(
                ValidationStatus.INCONCLUSIVE,
                workspace_status=WorkspaceStatus.CREATED if temp_root_name else WorkspaceStatus.NOT_CREATED,
                patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                warnings=["ACL or extended-attribute inspection failed or found unsupported metadata"],
                limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION],
            )
        except WorkspaceChangedError:
            report = emit(
                ValidationStatus.INCONCLUSIVE,
                workspace_status=WorkspaceStatus.CREATED if temp_root_name else WorkspaceStatus.NOT_CREATED,
                patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                warnings=["repository changed or became unstable while preparing validation copies"],
                limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION],
            )
        except WorkspaceCleanupError as error:
            if temp_root_name is None and error.created_name.startswith("nexcode-validation-"):
                temp_root_name = error.created_name
                temp_root_path = temp_base / temp_root_name
            report = emit(ValidationStatus.FAILED,
                          workspace_status=WorkspaceStatus.CREATED if temp_root_name else WorkspaceStatus.NOT_CREATED,
                          error="temporary workspace creation or cleanup failed")
        except WorkspaceError as error:
            report = emit(ValidationStatus.BLOCKED,
                          workspace_status=WorkspaceStatus.CREATED if temp_root_name else WorkspaceStatus.NOT_CREATED,
                          error=str(error))
        except Exception:
            report = emit(ValidationStatus.FAILED,
                          workspace_status=WorkspaceStatus.CREATED if temp_root_name else WorkspaceStatus.NOT_CREATED,
                          error="validation infrastructure failed")
        finally:
            if temp_root_name is not None and temp_base_fd is not None:
                try:
                    _verify_open_temp_base(temp_base, temp_base_fd, root)
                except Exception:
                    report.status = ValidationStatus.FAILED
                    report.warnings.append("temporary base containment changed before cleanup")
                try:
                    remove_tree_at(temp_base_fd, temp_root_name)
                    if report.workspace_status is not WorkspaceStatus.CLEANUP_FAILED:
                        report.workspace_status = WorkspaceStatus.CLEANED
                except Exception:
                    report.workspace_status = WorkspaceStatus.CLEANUP_FAILED
                    report.workspace_orphaned = True
                    report.status = ValidationStatus.FAILED
                    report.error = "temporary workspace may be orphaned because cleanup failed"
                    report.warnings.append("workspace cleanup failed; manual cleanup may be required")
    return report


def _apply_and_validate(request: ValidationRequest, root: Path, base_copy: Path, patched_copy: Path,
                        original_hashes: dict[str, str],
                        base_manifest: tuple[tuple[str, str, int, int, int, str], ...],
                        base_copy_fd: int, patched_copy_fd: int,
                        excluded: tuple[str, ...] = (),
                        ownership_note: str | None = None) -> ValidationReport:
    limits = request.limits
    excluded_dirs = frozenset(excluded)

    def emit(status: ValidationStatus, **kwargs) -> ValidationReport:
        if ownership_note is not None:
            kwargs["limitations"] = [*kwargs.get("limitations", []), ownership_note]
        return _report(status, excluded=excluded, **kwargs)

    try:
        if entries_differ(build_tree_manifest(base_copy, limits, excluded=excluded_dirs), base_manifest):
            return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                        warnings=["baseline workspace manifest changed before patch application"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION])
    except WorkspaceMetadataError:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                    warnings=["ACL or extended-attribute inspection failed or found unsupported metadata"],
                    limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION])
    except WorkspaceChangedError:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.NOT_ATTEMPTED,
                    warnings=["baseline workspace changed before patch application"],
                    limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION])
    try:
        apply_patch(request.patch, patched_copy, original_hashes)
    except PatchApplicationError as error:
        cause: BaseException | None = error
        seen: set[int] = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(cause, WorkspaceMetadataError):
                return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                            patch_status=PatchApplicationStatus.FAILED,
                            warnings=["ACL or extended-attribute metadata changed or was unsupported during patch application"])
            cause = cause.__cause__ or cause.__context__
        return emit(ValidationStatus.BLOCKED, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.FAILED,
                    error="patch could not be safely applied to isolated copy")
    try:
        # Recheck both trees after replacement and before test code runs. The
        # patched manifest is retained so the tree that is actually executed can
        # be compared with the tree that was validated.
        patched_manifest = build_tree_manifest(patched_copy, limits, excluded=excluded_dirs)
        if entries_differ(build_tree_manifest(base_copy, limits, excluded=excluded_dirs), base_manifest):
            return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.APPLIED,
                        warnings=["baseline workspace manifest changed after patch application"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION])
    except WorkspaceMetadataError:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED,
                    warnings=["ACL or extended-attribute inspection failed or found unsupported metadata before execution"])
    except WorkspaceChangedError:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED,
                    warnings=["workspace metadata or contents changed before execution"])
    if not request.execute_tests:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED,
                    warnings=["test execution was skipped"],
                    limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION])
    assert request.execution is not None
    baseline = _run_sanitized(request.execution, base_copy, root, request.include_raw_output, base_copy_fd)
    try:
        # Re-verify both workspaces immediately before the patched execution. The
        # baseline run is itself untrusted code, and the two copies share a parent
        # directory, so the patched tree is compared with the manifest retained
        # at patch time and the baseline is compared with every recorded entry.
        if entries_differ(_post_run_manifest(patched_copy, patched_copy_fd, limits, excluded_dirs),
                          patched_manifest):
            return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.APPLIED,
                        warnings=["patched workspace changed while the baseline tests ran; patched tests were "
                                  "not executed because the comparison would not reflect the validated patch"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION, DETERMINISM_LIMITATION])
        if not _manifest_retained(base_manifest,
                                  _post_run_manifest(base_copy, base_copy_fd, limits, excluded_dirs)):
            return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                        patch_status=PatchApplicationStatus.APPLIED,
                        warnings=["baseline workspace entries changed while the baseline tests ran; patched "
                                  "tests were not executed because the comparison would not reflect the baseline"],
                        limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION, DETERMINISM_LIMITATION])
    except WorkspaceMetadataError as error:
        return emit(
            ValidationStatus.INCONCLUSIVE,
            workspace_status=WorkspaceStatus.CREATED,
            patch_status=PatchApplicationStatus.APPLIED,
            baseline=baseline,
            warnings=[f"Metadata verification failed before patched execution: {error}"],
        )
    except (WorkspaceError, OSError) as error:
        return emit(
            ValidationStatus.INCONCLUSIVE,
            workspace_status=WorkspaceStatus.CREATED,
            patch_status=PatchApplicationStatus.APPLIED,
            baseline=baseline,
            warnings=[f"Workspace could not be re-verified before patched execution: {error}"],
            limitations=[SNAPSHOT_LIMITATION, TEMP_BASE_LIMITATION],
        )
    patched = _run_sanitized(request.execution, patched_copy, root, request.include_raw_output, patched_copy_fd)
    try:
        # The tree that was actually executed must still be the tree that was
        # verified, so the patched workspace is re-manifested and compared with
        # the manifest retained at patch time. Additions are accepted only under
        # the documented artifact policy.
        changed, unexpected = _patched_integrity(
            patched_manifest, _post_run_manifest(patched_copy, patched_copy_fd, limits, excluded_dirs))
    except WorkspaceMetadataError:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED,
                    warnings=["ACL or extended-attribute metadata appeared in the patched workspace during "
                              "execution; the result cannot be verified"],
                    limitations=[SNAPSHOT_LIMITATION, GENERATED_ARTIFACTS_POLICY])
    except (WorkspaceError, OSError) as error:
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED,
                    warnings=[f"patched workspace could not be re-verified after execution: {error}"],
                    limitations=[SNAPSHOT_LIMITATION, GENERATED_ARTIFACTS_POLICY])
    if changed or unexpected:
        integrity_warnings = []
        if changed:
            integrity_warnings.append(
                "patched workspace files changed or disappeared during test execution: " + _brief(changed))
        if unexpected:
            integrity_warnings.append(
                "patched workspace gained files that are not documented test artifacts: " + _brief(unexpected))
        return emit(ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CREATED,
                    patch_status=PatchApplicationStatus.APPLIED, warnings=integrity_warnings,
                    limitations=[SNAPSHOT_LIMITATION, GENERATED_ARTIFACTS_POLICY, DETERMINISM_LIMITATION])
    comparison = compare_runs(baseline, patched)
    warnings = [*comparison.warnings, *baseline.execution_warnings, *patched.execution_warnings]
    report = emit(
        _status(comparison), workspace_status=WorkspaceStatus.CREATED,
        patch_status=PatchApplicationStatus.APPLIED, baseline=baseline, patched=patched,
        comparison_status=comparison.status, resolved=comparison.resolved_failures,
        new=comparison.new_failures, regressions=comparison.regressions,
        unchanged=comparison.unchanged_failures, warnings=warnings,
        limitations=[SANDBOX_LIMITATION, OUTPUT_LIMITATION, DETERMINISM_LIMITATION, SNAPSHOT_LIMITATION,
                     TEMP_BASE_LIMITATION, GENERATED_ARTIFACTS_POLICY,
                     "Passing tests provide evidence of behavior, not proof of correctness."],
        output_policy="redacted_opt_in" if request.include_raw_output else "omitted",
    )
    return _scrub_report_identifiers(report, baseline, patched, request.execution.test_ids)


def _open_verified_temp_base(base: Path, root: Path) -> int:
    require_secure_fs()
    if path_is_within(base, root):
        raise WorkspaceError("temporary base must be outside the repository")
    descriptor = open_trusted_directory_fd(base)
    try:
        info = os.fstat(descriptor)
        if not os.path.isdir(base) or path_is_within(base.resolve(strict=True), root):
            raise WorkspaceError("temporary base is not safely outside the repository")
        path_info = os.stat(base, follow_symlinks=False)
        if (info.st_dev, info.st_ino) != (path_info.st_dev, path_info.st_ino):
            raise WorkspaceError("temporary base changed while opening")
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _verify_open_temp_base(base: Path, descriptor: int, root: Path) -> None:
    current_fd: int | None = None
    try:
        try:
            info = os.fstat(descriptor)
            current_fd = open_trusted_directory_fd(base)
            path_info = os.fstat(current_fd)
            resolved_base = base.resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as error:
            raise WorkspaceError("temporary base changed during workspace creation") from error
        if (info.st_dev, info.st_ino) != (path_info.st_dev, path_info.st_ino):
            raise WorkspaceError("temporary base changed during workspace creation")
        if path_is_within(resolved_base, root):
            raise WorkspaceError("temporary base moved into the repository")
    finally:
        if current_fd is not None:
            os.close(current_fd)


def _verify_workspace_boundary(temp_base: Path, temp_base_fd: int, source_root: Path,
                               workspace_root: Path, workspace_root_fd: int,
                               workspace: Path | None = None,
                               workspace_fd: int | None = None) -> None:
    """Recheck base trust, lexical containment, and descriptor/path identity."""
    _verify_open_temp_base(temp_base, temp_base_fd, source_root)
    _verify_child_path(workspace_root, workspace_root_fd)
    if path_is_within(workspace_root.resolve(strict=True), source_root):
        raise WorkspaceError("temporary workspace is inside the source repository")
    if workspace is not None:
        if workspace_fd is None or not path_is_within(workspace, workspace_root):
            raise WorkspaceError("copy workspace is outside its temporary workspace root")
        _verify_child_path(workspace, workspace_fd)


def _post_run_manifest(workspace: Path, descriptor: int, limits,
                       excluded: frozenset[str]) -> tuple[tuple[str, str, int, int, int, str], ...]:
    """Manifest a workspace from its pinned descriptor after execution.

    The descriptor names the directory object that was verified before the run,
    so it is the only acceptable source for what the run actually saw. The path
    is used only to confirm it still names that same object: a workspace renamed
    away and replaced during execution is reported as unverifiable instead of
    being manifested from whatever now occupies the path.
    """
    expected = os.fstat(descriptor)
    try:
        current_fd = open_directory_fd(workspace)
    except OSError as error:
        raise WorkspaceIdentityError(
            "workspace path no longer names the verified directory") from error
    try:
        actual = os.fstat(current_fd)
    finally:
        os.close(current_fd)
    if not _same_directory(expected, actual):
        raise WorkspaceIdentityError("workspace path no longer names the verified directory")
    return build_tree_manifest(workspace, limits, source_fd=descriptor, excluded=excluded)


def _verify_child_path(path: Path, descriptor: int) -> None:
    assert_no_unsupported_metadata(descriptor)
    path_fd = open_directory_fd(path)
    try:
        assert_no_unsupported_metadata(path_fd)
        expected, actual = os.fstat(descriptor), os.fstat(path_fd)
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            raise WorkspaceError("temporary workspace path changed during creation")
    finally:
        os.close(path_fd)


def _validate_exclusions(values: list[str], root: Path) -> tuple[str, ...]:
    """Reject exclusions that are unsafe, unnormalized, or not source directories."""
    if not values:
        return ()
    resolved: list[str] = []
    for value in values:
        try:
            relative = validate_relative_path(value)
        except ValueError as error:
            raise ExclusionError("excluded directories must be normalized POSIX relative paths") from error
        if relative is None:
            raise ExclusionError("excluded directories must be normalized POSIX relative paths")
        target = root.joinpath(*PurePosixPath(relative).parts)
        try:
            info = os.stat(target, follow_symlinks=False)
        except OSError as error:
            raise ExclusionError(f"excluded directory does not exist in the repository: {relative}") from error
        if not stat.S_ISDIR(info.st_mode):
            raise ExclusionError(f"excluded path is not a directory in the repository: {relative}")
        resolved.append(relative)
    return tuple(resolved)


def _is_excluded(path: str, excluded: tuple[str, ...]) -> bool:
    """Return True when a repository-relative path lies in an excluded subtree."""
    return any(path == entry or path.startswith(entry + "/") for entry in excluded)


def _manifest_retained(expected, actual) -> bool:
    """Return True when every recorded entry is still present and unchanged.

    Entries the execution itself created (bytecode caches, coverage data) are
    tolerated; recorded files that were modified or removed are not.
    """
    observed = {entry[0]: entry for entry in actual}
    for entry in expected:
        current = observed.get(entry[0])
        if current is None:
            # A recorded file or directory was removed by the execution itself.
            return False
        if entries_differ((entry,), (current,)):
            return False
    return True


def _same_directory(left, right) -> bool:
    """Return True when two stat results describe the same filesystem object."""
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _is_generated_artifact(path: str) -> bool:
    """Return True when a repository-relative path matches the artifact policy."""
    parts = path.split("/")
    if any(part.startswith(".nexcode-runtime-") for part in parts):
        return True
    if any(part in _GENERATED_ARTIFACT_DIRECTORIES for part in parts):
        return True
    return any(fnmatch.fnmatch(parts[-1], pattern) for pattern in _GENERATED_ARTIFACT_FILES)


def _patched_integrity(expected, actual) -> tuple[list[str], list[str]]:
    """Compare the executed patched tree with the manifest retained at patch time.

    Returns the recorded entries that changed or disappeared, and the added
    entries the documented artifact policy does not allow.
    """
    observed = {entry[0]: entry for entry in actual}
    recorded = {entry[0] for entry in expected}
    changed = sorted(entry[0] for entry in expected
                     if entry[0] not in observed or entries_differ((entry,), (observed[entry[0]],)))
    unexpected = sorted(entry[0] for entry in actual
                        if entry[0] not in recorded and not _is_generated_artifact(entry[0]))
    return changed, unexpected


def _brief(paths: list[str], limit: int = 8) -> str:
    """Return a bounded comma-separated list of repository-relative paths."""
    listed = ", ".join(paths[:limit])
    return listed if len(paths) <= limit else f"{listed}, ... ({len(paths)} total)"


def _scrub_report_identifiers(report: ValidationReport, baseline: TestRunResult,
                              patched: TestRunResult,
                              selected_identifiers: list[str] | None = None) -> ValidationReport:
    """Replace raw test IDs throughout the public report with report-scoped HMACs."""
    identifiers = {row.test_id for run in (baseline, patched) for row in run.test_results}
    identifiers.update(selected_identifiers or [])
    key = secrets.token_bytes(32)
    mapping = {
        identifier: "test-" + hmac.new(key, identifier.encode("utf-8"), "sha256").hexdigest()[:24]
        for identifier in identifiers
    }
    replacements = sorted(mapping.items(), key=lambda item: len(item[0]), reverse=True)

    preserved_fields = {
        "status", "workspace_status", "patch_status", "comparison_status",
        "execution_output_policy", "limitations", "execution_id",
    }

    def scrub(value, field_name: str | None = None):
        if field_name in preserved_fields:
            return value
        if isinstance(value, str):
            for original, safe in replacements:
                value = value.replace(original, safe)
            # Identifiers that never appeared as parsed results (skipped at
            # collection, dropped by the parser) are absent from the mapping, so
            # the remaining text still passes through best-effort redaction.
            return redact_secrets(value)[0]
        if isinstance(value, list):
            return [scrub(item, field_name) for item in value]
        if isinstance(value, dict):
            return {k: scrub(item, k) for k, item in value.items()}
        return value

    payload = scrub(report.model_dump(mode="python"))
    # The recursively serialized enum values are strings; this is safe here
    # because the report was strictly constructed and validated beforehand.
    return ValidationReport.model_validate(payload, strict=False)


def _choose_temp_base(configured: str | None, root: Path) -> Path:
    if configured is not None:
        base = Path(configured).expanduser().resolve(strict=True)
        if not base.is_dir() or path_is_within(base, root):
            raise ValueError("temporary base must be a directory outside the repository")
        if not os.access(base, os.W_OK | os.X_OK):
            raise ValueError("temporary base is not writable")
        return base
    # Ignore inherited TMPDIR/TEMP/TMP. These fixed system locations are validated below.
    candidates = [Path("/tmp"), Path("/var/tmp")] if os.name == "posix" else []
    system_root = os.environ.get("SystemRoot")
    if system_root and os.name == "nt":
        candidates.append(Path(system_root) / "Temp")
    for candidate in candidates:
        try:
            base = candidate.resolve(strict=True)
            if base.is_dir() and not path_is_within(base, root) and os.access(base, os.W_OK | os.X_OK):
                return base
        except OSError:
            continue
    raise ValueError("no trusted temporary base directory is available")


def _validate_execution_config(config: TestExecutionRequest, root: Path) -> None:
    if Path(config.repository_root).expanduser().resolve(strict=True) != root:
        raise ValueError("execution configuration must target the source repository")
    for value in config.test_paths:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("test paths must be relative to the source repository")
        validate_relative_path(value)
    if config.working_directory:
        validate_relative_path(config.working_directory)
    for item in config.test_ids:
        selector_path = item.split("::", 1)[0]
        if (Path(selector_path).is_absolute() or "\\" in selector_path
                or (len(selector_path) > 1 and selector_path[1] == ":") or ".." in Path(selector_path).parts):
            raise ValueError("test selectors must use relative repository paths")
    for key in ("HOME", "TMPDIR", "TEMP", "TMP"):
        value = config.environment.get(key)
        if value is None:
            continue
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            raise ValueError(f"{key} must be an absolute path")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_dir():
            raise ValueError(f"{key} must identify an existing directory")
        if path_is_within(resolved, root):
            raise ValueError(f"{key} cannot resolve inside the source repository")
    path_value = config.environment.get("PATH")
    if path_value is not None:
        for entry in path_value.split(os.pathsep):
            if not entry or not Path(entry).is_absolute():
                raise ValueError("PATH entries must be non-empty absolute paths")
            resolved = Path(entry).resolve(strict=True)
            if not resolved.is_dir():
                raise ValueError("PATH entries must identify existing directories")
            if path_is_within(resolved, root):
                raise ValueError("PATH cannot contain the source repository")
    # Read-only command construction validates selections and the working directory before copies exist.
    build_execution_command(config)


def _run_sanitized(config: TestExecutionRequest, workspace: Path, original_root: Path,
                   include_raw_output: bool, copy_descriptor: int) -> TestRunResult:
    runtime_name: str | None = None
    runtime_fd: int | None = None
    workspace_fd: int | None = None
    pinned_fd: int | None = None
    cleanup_failed = False
    try:
        # Execution is bound to the directory object that was verified rather
        # than to a path: the copy descriptor has been held since the manifest
        # checks, so a workspace swapped in afterwards is detected instead of
        # being executed.
        pinned_fd = os.dup(copy_descriptor)
        pinned_info = os.fstat(pinned_fd)
        workspace_fd = open_directory_fd(workspace)
        if not _same_directory(pinned_info, os.fstat(workspace_fd)):
            raise WorkspaceIdentityError("workspace directory no longer matches the verified copy")
        try:
            runtime_name, runtime_fd = create_directory_at(workspace_fd, ".nexcode-runtime-")
        except WorkspaceCleanupError as error:
            runtime_name = error.created_name
            raise
        assert_no_unsupported_metadata(runtime_fd)
        runtime_path = workspace / runtime_name
        runtime_dirs: dict[str, Path] = {}
        for key in ("HOME", "TMPDIR", "TEMP", "TMP"):
            name = key.lower()
            # Created and opened relative to the pinned runtime descriptor, so no
            # path is resolved to create anything. The subsequent path lookup
            # only confirms the string handed to the test process still names the
            # object that was created through the descriptor.
            os.mkdir(name, 0o700, dir_fd=runtime_fd)
            child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=runtime_fd)
            try:
                info = os.fstat(child_fd)
                if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
                    raise WorkspaceIdentityError("execution runtime directory has unsafe permissions")
                assert_no_unsupported_metadata(child_fd)
                directory_path = runtime_path / name
                try:
                    path_info = os.stat(directory_path, follow_symlinks=False)
                except OSError as error:
                    raise WorkspaceIdentityError(
                        "execution runtime directory path no longer names the created directory") from error
                if not _same_directory(info, path_info):
                    raise WorkspaceIdentityError(
                        "execution runtime directory path no longer names the created directory")
            finally:
                os.close(child_fd)
            runtime_dirs[key] = directory_path
        environment = {key: value for key, value in config.environment.items()
                       if key in {"LANG", "LC_ALL", "LC_CTYPE"}}
        # This private marker is attached only after the disposable workspace and
        # its directory identity have been verified. The runner strips it before
        # constructing the child environment.
        environment["_NEXCODE_INTERNAL_MACOS_SANDBOX"] = "1"
        environment["PATH"] = config.environment.get("PATH", _safe_inherited_path(original_root))
        environment.update({key: str(value) for key, value in runtime_dirs.items()})
        # Launch is bound to the pinned descriptor and to the identity it had when
        # the tree was verified: the runner and launcher never resolve this path
        # to choose a working directory, and the launcher re-checks the identity
        # immediately before it enters the directory.
        execution = config.model_copy(update={
            "repository_root": str(workspace), "environment": environment,
            "launch_directory_fd": pinned_fd,
            "launch_directory_identity": (pinned_info.st_dev, pinned_info.st_ino),
        })
        run = run_tests(execution)
        if not include_raw_output:
            run = run.model_copy(update={
                "stdout": "", "stderr": "",
                "test_results": [row.model_copy(update={
                    "stdout": "", "stderr": "", "failure_message": None, "traceback": None,
                }) for row in run.test_results],
            })
        else:
            run = _redact_execution_output(run)
        run = _scrub_paths(run, workspace.resolve(strict=True), original_root)
    except WorkspaceMetadataError:
        now = datetime.now(timezone.utc)
        run = TestRunResult(
            execution_id="validation-metadata-error", status=ExecutionStatus.INCOMPLETE,
            summary=TestRunSummary(total=0, passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0),
            duration_seconds=0, selected_test_count=len(config.test_ids), output_capture_complete=False,
            process_group_cleanup_complete=False,
            execution_warnings=["ACL or extended-attribute inspection failed or found unsupported metadata in execution runtime"],
            started_at=now, completed_at=now, working_directory="",
        )
    except WorkspaceIdentityError as error:
        now = datetime.now(timezone.utc)
        run = TestRunResult(
            execution_id="validation-identity-error", status=ExecutionStatus.INCOMPLETE,
            summary=TestRunSummary(total=0, passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0),
            duration_seconds=0, selected_test_count=len(config.test_ids), output_capture_complete=False,
            process_group_cleanup_complete=False,
            execution_warnings=[f"workspace identity could not be established before execution: {error}"],
            started_at=now, completed_at=now, working_directory="",
        )
    except Exception as error:
        now = datetime.now(timezone.utc)
        run = TestRunResult(
            execution_id="validation-execution-error", status=ExecutionStatus.ERROR,
            summary=TestRunSummary(total=0, passed=0, failed=0, errors=0, skipped=0, cancelled=0, not_run=0),
            duration_seconds=0, selected_test_count=len(config.test_ids), output_capture_complete=False,
            process_group_cleanup_complete=False, execution_warnings=["execution engine could not complete safely"],
            started_at=now, completed_at=now, working_directory="",
        )
    finally:
        if workspace_fd is not None and runtime_name is not None:
            try:
                remove_tree_at(workspace_fd, runtime_name)
            except Exception:
                cleanup_failed = True
        for descriptor in (runtime_fd, workspace_fd, pinned_fd):
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
    if cleanup_failed:
        run = run.model_copy(update={
            "status": ExecutionStatus.INCOMPLETE, "process_group_cleanup_complete": False,
            "execution_warnings": [*run.execution_warnings, "execution runtime cleanup failed"],
        })
    return run


def _redact_execution_output(run: TestRunResult) -> TestRunResult:
    def redact(value: str | None) -> str | None:
        return redact_secrets(value)[0] if value is not None else None
    rows = [row.model_copy(update={
        "stdout": redact(row.stdout) or "", "stderr": redact(row.stderr) or "",
        "failure_message": redact(row.failure_message), "traceback": redact(row.traceback),
    }) for row in run.test_results]
    return run.model_copy(update={"stdout": redact(run.stdout) or "", "stderr": redact(run.stderr) or "",
                                  "test_results": rows})


def _safe_inherited_path(original_root: Path) -> str:
    entries: list[str] = []
    for item in os.environ.get("PATH", os.defpath).split(os.pathsep):
        if not item:
            continue
        candidate = Path(item).expanduser()
        if not candidate.is_absolute():
            continue
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir() and not path_is_within(resolved, original_root):
            entries.append(str(resolved))
    return os.pathsep.join(entries) or os.defpath


def _scrub_paths(run: TestRunResult, workspace: Path, original_root: Path) -> TestRunResult:
    # The shared temporary validation root is scrubbed as well: replacing only the
    # copy and the source would still disclose the host's temporary layout.
    paths = sorted(((str(workspace), "<repository>"),
                    (str(original_root.resolve(strict=True)), "<repository>"),
                    (str(workspace.parent), "<temporary-workspace>")),
                   key=lambda item: len(item[0]), reverse=True)
    def scrub(value: str | None) -> str | None:
        if value is None:
            return None
        for path, replacement in paths:
            value = value.replace(path, replacement)
        return value
    rows = [row.model_copy(update={
        "stdout": scrub(row.stdout) or "",
        "stderr": scrub(row.stderr) or "", "failure_message": scrub(row.failure_message),
        "traceback": scrub(row.traceback),
    }) for row in run.test_results]
    return run.model_copy(update={
        "working_directory": "", "command": [scrub(item) or "" for item in run.command],
        "stdout": scrub(run.stdout) or "", "stderr": scrub(run.stderr) or "", "test_results": rows,
    })


def _status(comparison) -> ValidationStatus:
    if comparison.status in {ComparisonStatus.INCOMPLETE, ComparisonStatus.NOT_COMPARABLE,
                             ComparisonStatus.AGGREGATE_LIMITED}:
        if comparison.regressions or comparison.new_failures:
            return ValidationStatus.REGRESSION_DETECTED
        if comparison.resolved_failures and comparison.unchanged_failures:
            return ValidationStatus.IMPROVED_WITH_REMAINING_FAILURES
        if comparison.unchanged_failures:
            return ValidationStatus.UNCHANGED
        return ValidationStatus.INCONCLUSIVE
    if comparison.regressions or comparison.new_failures:
        return ValidationStatus.REGRESSION_DETECTED
    if comparison.resolved_failures and comparison.unchanged_failures:
        return ValidationStatus.IMPROVED_WITH_REMAINING_FAILURES
    if comparison.resolved_failures:
        return ValidationStatus.VERIFIED
    if comparison.unchanged_failures or comparison.status is ComparisonStatus.INDIVIDUAL:
        return ValidationStatus.UNCHANGED
    return ValidationStatus.INCONCLUSIVE


def _report(status: ValidationStatus, *, workspace_status: WorkspaceStatus = WorkspaceStatus.NOT_CREATED,
            patch_status: PatchApplicationStatus = PatchApplicationStatus.NOT_ATTEMPTED,
            baseline: TestRunResult | None = None, patched: TestRunResult | None = None,
            comparison_status: ComparisonStatus = ComparisonStatus.NOT_COMPARABLE,
            resolved: list[str] | None = None, new: list[str] | None = None,
            regressions: list[str] | None = None, unchanged: list[str] | None = None,
            warnings: list[str] | None = None, limitations: list[str] | None = None,
            output_policy: str = "omitted", error: str | None = None,
            excluded: tuple[str, ...] = ()) -> ValidationReport:
    report_limitations = list(limitations or [])
    if excluded:
        report_limitations.append(
            "Excluded directories (not copied, manifested, or executed): " + ", ".join(excluded))
    for limitation in (EXCLUSION_POLICY, METADATA_LIMITATION):
        if limitation not in report_limitations:
            report_limitations.append(limitation)
    return ValidationReport(status=status, workspace_status=workspace_status, patch_status=patch_status,
                            baseline_execution=baseline, patched_execution=patched,
                            comparison_status=comparison_status, resolved_failures=resolved or [],
                            new_failures=new or [], regressions=regressions or [],
                            unchanged_failures=unchanged or [], excluded_directories=list(excluded),
                            warnings=warnings or [], limitations=report_limitations,
                            execution_output_policy=output_policy, error=error)
