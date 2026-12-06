"""Regression tests for the Milestone 16 independent security review findings."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from intelligence.execution_engine.models import (
    ExecutionStatus, TestCaseExecutionResult, TestExecutionRequest, TestRunResult, TestRunSummary,
)
from intelligence.repair_engine.models import GeneratedPatch, PatchFile, RepairActionType
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import (
    ValidationRequest, ValidationStatus, WorkspaceLimits, WorkspaceStatus, validate_behavior,
)
from intelligence.validation_engine.applier import ADDED_FILE_MODE, apply_patch
from intelligence.validation_engine.orchestrator import (
    DETERMINISM_LIMITATION, GENERATED_ARTIFACTS_POLICY, GROUP_LIMITATION, PLATFORM_LIMITATION,
    _is_generated_artifact, _manifest_retained,
)
from intelligence.validation_engine.workspace import (
    WorkspaceError, WorkspaceMetadataError, WorkspaceUnsupportedPlatformError, build_tree_manifest,
    copy_repository, entries_differ, ownership_classification, require_secure_fs,
)
from repair_helpers import make_context, make_patch


def run(rows, *, status=None, failed=None, total=None):
    cases = [TestCaseExecutionResult(test_id=name, status=state) for name, state in rows]
    failed_count = sum(row.status is ExecutionStatus.FAILED for row in cases) if failed is None else failed
    total_count = len(cases) if total is None else total
    status = status or (ExecutionStatus.FAILED if failed_count else ExecutionStatus.PASSED)
    return TestRunResult(
        execution_id="run", status=status,
        summary=TestRunSummary(total=total_count, passed=max(0, total_count - failed_count),
                               failed=failed_count, errors=0, skipped=0, cancelled=0, not_run=0),
        test_results=cases, duration_seconds=0, selected_test_count=len(cases),
    )


def _request(tmp_path, repair, *, execute=False, **kwargs):
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST) if execute else None
    return ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                             execute_tests=execute, execution_authorized=execute, execution=config, **kwargs)


def _copy_directories(root):
    return sorted(path.name for path in Path(root).parent.glob("*-*"))

# --------------------------------------------------------------------------------------
# Priority 1: workspace integrity around the patched execution
# --------------------------------------------------------------------------------------


def test_patched_workspace_mutation_during_baseline_execution_skips_patched_run(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    seen = []

    def fake_run(config):
        seen.append(config)
        if len(seen) == 1:
            patched = next(Path(config.repository_root).parent.glob("patched-*"))
            (patched / "app" / "service.py").write_text("def calculate(value):\n    return value + 9\n")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)])

    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert len(seen) == 1, "patched tests must not run after the patched tree changed"
    assert any("patched workspace changed" in warning for warning in report.warnings)
    assert report.workspace_status is WorkspaceStatus.CLEANED


def test_baseline_workspace_mutation_during_baseline_execution_skips_patched_run(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    seen = []

    def fake_run(config):
        seen.append(config)
        (Path(config.repository_root) / "app" / "service.py").write_text(
            "def calculate(value):\n    return value + 42\n")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)])

    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert len(seen) == 1, "patched tests must not run after the baseline tree changed"
    assert any("baseline workspace entries changed" in warning for warning in report.warnings)


def test_manifest_retained_tolerates_execution_artifacts_but_not_modification(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    (source / "module.py").write_text("VALUE = 1\n")
    manifest = build_tree_manifest(source, WorkspaceLimits())

    (source / "cache").mkdir()
    (source / "cache" / "compiled.pyc").write_bytes(b"artifact")
    assert _manifest_retained(manifest, build_tree_manifest(source, WorkspaceLimits()))

    (source / "module.py").write_text("VALUE = 2\n")
    assert not _manifest_retained(manifest, build_tree_manifest(source, WorkspaceLimits()))


def test_removed_baseline_entry_breaks_retention(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    (source / "module.py").write_text("VALUE = 1\n")
    manifest = build_tree_manifest(source, WorkspaceLimits())
    (source / "module.py").unlink()
    assert not _manifest_retained(manifest, build_tree_manifest(source, WorkspaceLimits()))

# --------------------------------------------------------------------------------------
# Priority 2: ownership equivalence
# --------------------------------------------------------------------------------------


def test_manifest_records_owner_and_group(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    target = source / "module.py"
    target.write_text("VALUE = 1\n")
    manifest = build_tree_manifest(source, WorkspaceLimits())
    entry = next(item for item in manifest if item[0] == "module.py")
    assert entry[1] == "file"
    assert entry[3] == target.stat().st_uid
    assert entry[4] == target.stat().st_gid
    assert len(entry) == 6


def test_entries_differ_detects_owner_change_and_ignores_group_only():
    base = (("", "directory", 0o755, 1000, 20, ""), ("app", "directory", 0o755, 1000, 20, ""))
    same_group_shift = (("", "directory", 0o755, 1000, 0, ""), ("app", "directory", 0o755, 1000, 0, ""))
    other_owner = (("", "directory", 0o755, 1001, 20, ""), ("app", "directory", 0o755, 1001, 20, ""))
    assert not entries_differ(base, same_group_shift)
    assert entries_differ(base, other_owner)


def test_ownership_classification_reports_foreign_group_and_exact():
    source = (("", "directory", 0o755, os.geteuid(), 20, ""),)
    foreign = (("", "directory", 0o755, os.geteuid() + 1, 20, ""),)
    other_group = (("", "directory", 0o755, os.geteuid(), 0, ""),)
    assert ownership_classification(source, foreign) == "foreign"
    assert ownership_classification(source, other_group) == "group"
    assert ownership_classification(source, source) == "exact"


def test_foreign_ownership_fails_closed_as_inconclusive(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    real = orchestrator.build_tree_manifest

    def foreign_owner(source, limits, **kwargs):
        manifest = real(source, limits, **kwargs)
        return tuple(item[:3] + (item[3] + 1,) + item[4:] for item in manifest)

    monkeypatch.setattr(orchestrator, "build_tree_manifest", foreign_owner)
    report = validate_behavior(_request(tmp_path, repair))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "not_attempted"
    assert any("owned by another user" in warning for warning in report.warnings)


def test_a_temporary_base_with_the_source_group_yields_exact_ownership(tmp_path):
    """The documented escape hatch: a same-group base reproduces ownership exactly."""
    _, _, _, _, repair = make_context(tmp_path)
    base = tmp_path.parent / "trusted-base"
    base.mkdir(exist_ok=True)
    base.chmod(0o700)
    assert base.stat().st_gid == tmp_path.stat().st_gid
    report = validate_behavior(_request(tmp_path, repair, temporary_base_directory=str(base)))
    assert GROUP_LIMITATION not in report.limitations
    assert not any("owned by another user" in warning for warning in report.warnings)


def test_group_substitution_is_reported_rather_than_claimed_equal(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    real = orchestrator.build_tree_manifest

    def other_group(source, limits, **kwargs):
        manifest = real(source, limits, **kwargs)
        if "baseline-" in str(source) or "patched-" in str(source):
            return tuple(item[:4] + (item[4] + 1,) + item[5:] for item in manifest)
        return manifest

    monkeypatch.setattr(orchestrator, "build_tree_manifest", other_group)
    report = validate_behavior(_request(tmp_path, repair))
    assert GROUP_LIMITATION in report.limitations
    assert not any("manifest mismatch" in warning for warning in report.warnings)
    assert not any("owned by another user" in warning for warning in report.warnings)

# --------------------------------------------------------------------------------------
# Priority 3: added-file permissions
# --------------------------------------------------------------------------------------


def _add_patch(path="app/new_module.py", content="VALUE = 1\n"):
    return GeneratedPatch(
        patch_id="candidate-add", plan_id="a" * 64, diagnosis_id="b" * 64, summary="Add a module.",
        files=[PatchFile(file_path=path, operation=RepairActionType.ADD_FILE, new_file_content=content)],
    )


def test_added_files_receive_a_non_executable_default_mode(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    apply_patch(_add_patch(), workspace, {})
    added = workspace / "app" / "new_module.py"
    assert added.read_text() == "VALUE = 1\n"
    assert ADDED_FILE_MODE == 0o644
    assert stat.S_IMODE(added.stat().st_mode) == 0o644
    assert not os.access(added, os.X_OK)


def test_added_file_mode_is_applied_through_the_descriptor(tmp_path, monkeypatch):
    import intelligence.validation_engine.applier as applier
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    fchmod_calls = []
    real_fchmod = applier.os.fchmod

    def track_fchmod(descriptor, mode):
        fchmod_calls.append(mode)
        return real_fchmod(descriptor, mode)

    monkeypatch.setattr(applier.os, "fchmod", track_fchmod)
    apply_patch(_add_patch(), workspace, {})
    assert ADDED_FILE_MODE in fchmod_calls

# --------------------------------------------------------------------------------------
# Priority 4: platform handling
# --------------------------------------------------------------------------------------


def test_require_secure_fs_raises_a_platform_error_when_dir_fd_is_missing(monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    monkeypatch.setattr(workspace.os, "supports_dir_fd", set())
    with pytest.raises(WorkspaceUnsupportedPlatformError, match="unavailable on this platform"):
        require_secure_fs()


def test_unsupported_platform_is_blocked_and_not_reported_as_an_invalid_repository(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def unsupported():
        raise WorkspaceUnsupportedPlatformError("secure descriptor-relative operations are unavailable")

    monkeypatch.setattr(orchestrator, "require_secure_fs", unsupported)
    report = validate_behavior(_request(tmp_path, repair))
    assert report.status is ValidationStatus.BLOCKED
    assert report.error == PLATFORM_LIMITATION
    assert "invalid" not in (report.error or "")
    assert PLATFORM_LIMITATION in report.limitations
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_platform_error_is_not_a_metadata_error():
    assert not issubclass(WorkspaceUnsupportedPlatformError, WorkspaceMetadataError)
    assert issubclass(WorkspaceUnsupportedPlatformError, WorkspaceError)

# --------------------------------------------------------------------------------------
# Priority 5: opt-in exclusions and diagnosable traversal errors
# --------------------------------------------------------------------------------------


def _repo_with_symlinked_dependency(tmp_path):
    app = tmp_path / "app"
    tests = tmp_path / "tests"
    app.mkdir()
    tests.mkdir()
    (app / "service.py").write_text("def calculate(value):\n    return value + 1\n")
    (tests / "test_service.py").write_text(
        "from app.service import calculate\ndef test_calculate():\n    assert calculate(1) == 2\n")
    binary = tmp_path / "node_modules" / ".bin"
    binary.mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").parent.mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1\n")
    (binary / "tool").symlink_to(tmp_path / "node_modules" / "pkg" / "index.js")


def test_dependency_tree_with_a_symlink_blocks_by_default_and_names_the_entry(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    (tmp_path / "node_modules" / ".bin").mkdir(parents=True)
    target = tmp_path / "node_modules" / "pkg.js"
    target.write_text("module.exports = 1\n")
    (tmp_path / "node_modules" / ".bin" / "tool").symlink_to(target)
    report = validate_behavior(_request(tmp_path, repair))
    assert report.status is ValidationStatus.BLOCKED
    assert "node_modules/.bin/tool" in (report.error or "")
    assert report.excluded_directories == []


def test_excluded_directories_are_opt_in_skipped_and_reported(tmp_path):
    _repo_with_symlinked_dependency(tmp_path)
    _, _, _, _, repair = make_context(tmp_path)
    report = validate_behavior(_request(tmp_path, repair, excluded_directories=["node_modules"]))
    assert report.excluded_directories == ["node_modules"]
    assert any("node_modules" in limitation and "Excluded directories" in limitation
               for limitation in report.limitations)
    assert not any("symbolic link" in warning for warning in report.warnings)


def test_exclusion_must_exist_and_be_a_directory(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    missing = validate_behavior(_request(tmp_path, repair, excluded_directories=["missing"]))
    assert missing.status is ValidationStatus.BLOCKED
    assert "does not exist" in (missing.error or "")
    assert missing.excluded_directories == ["missing"]

    file_exclusion = validate_behavior(_request(tmp_path, repair, excluded_directories=["app/service.py"]))
    assert file_exclusion.status is ValidationStatus.BLOCKED
    assert "not a directory" in (file_exclusion.error or "")


@pytest.mark.parametrize("value", ["../outside", "/absolute", "app/../tests", "app\\service.py"])
def test_unsafe_exclusions_are_rejected(tmp_path, value):
    _, _, _, _, repair = make_context(tmp_path)
    report = validate_behavior(_request(tmp_path, repair, excluded_directories=[value]))
    assert report.status is ValidationStatus.BLOCKED
    assert "normalized POSIX relative paths" in (report.error or "")


def test_patch_targeting_an_excluded_directory_is_blocked(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    report = validate_behavior(_request(tmp_path, repair, excluded_directories=["app"]))
    assert report.status is ValidationStatus.BLOCKED
    assert report.patch_status.value == "rejected"
    assert "excluded from validation" in (report.error or "")


def test_excluded_directory_is_neither_copied_nor_manifested(tmp_path):
    source = tmp_path / "repo"
    (source / "vendor" / "pkg").mkdir(parents=True)
    (source / "keep.txt").write_text("keep")
    (source / "vendor" / "pkg" / "mod.py").write_text("VALUE = 1\n")
    ((source / "vendor" / "pkg" / "link")).symlink_to(source / "keep.txt")
    destination = tmp_path / "copy"
    destination.mkdir()
    excluded = frozenset({"vendor"})

    copy_repository(source, destination, WorkspaceLimits(), excluded=excluded)
    assert (destination / "keep.txt").read_text() == "keep"
    assert not (destination / "vendor").exists()
    assert build_tree_manifest(source, WorkspaceLimits(), excluded=excluded) == build_tree_manifest(
        destination, WorkspaceLimits(), excluded=excluded)


def test_file_limit_error_names_the_offending_entry(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    (source / "b.txt").write_text("b")
    destination = tmp_path / "copy"
    destination.mkdir()
    with pytest.raises(WorkspaceError, match="file limit at b.txt"):
        copy_repository(source, destination, WorkspaceLimits(max_files=1))


def test_hardlink_error_names_the_offending_entry(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    original = source / "one.txt"
    original.write_text("one")
    os.link(original, source / "two.txt")
    destination = tmp_path / "copy"
    destination.mkdir()
    with pytest.raises(WorkspaceError, match="hard-linked file: one.txt"):
        copy_repository(source, destination, WorkspaceLimits())

# --------------------------------------------------------------------------------------
# Priority 6: SELinux and other security metadata stay fail-closed but named
# --------------------------------------------------------------------------------------


def test_selinux_label_is_named_and_rejected(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    target = tmp_path / "module.py"
    target.write_text("VALUE = 1\n")
    monkeypatch.setattr(workspace, "_list_xattr_names",
                        lambda descriptor, flistxattr: {b"security.selinux"})
    with pytest.raises(WorkspaceMetadataError, match="security.selinux"):
        build_tree_manifest(tmp_path, WorkspaceLimits())


def test_capability_and_posix_acl_are_named_and_rejected(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    (tmp_path / "module.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(workspace, "_list_xattr_names",
                        lambda descriptor, flistxattr: {b"security.capability", b"system.posix_acl_access"})
    with pytest.raises(WorkspaceMetadataError) as error:
        build_tree_manifest(tmp_path, WorkspaceLimits())
    assert "security.capability" in str(error.value)
    assert "system.posix_acl_access" in str(error.value)


def test_selinux_limitation_is_platform_specific(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    report = validate_behavior(_request(tmp_path, repair))
    assert any("security.selinux" in limitation for limitation in report.limitations)

# --------------------------------------------------------------------------------------
# Priority 7: remaining hardening
# --------------------------------------------------------------------------------------


def test_single_run_determinism_limitation_accompanies_a_verified_report(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    results = iter([
        run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)]),
        run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)], status=ExecutionStatus.PASSED),
    ])
    monkeypatch.setattr(orchestrator, "run_tests", lambda _config: next(results))
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.VERIFIED
    assert DETERMINISM_LIMITATION in report.limitations


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_group_probe_rejects_a_reused_process_id(monkeypatch):
    import intelligence.execution_engine.runner as runner
    monkeypatch.setattr(runner.os, "getpgid", lambda group_id: group_id + 1)
    assert runner._group_exists(4242) is False


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_group_probe_accepts_our_own_group(monkeypatch):
    import intelligence.execution_engine.runner as runner
    monkeypatch.setattr(runner.os, "getpgid", lambda group_id: group_id)
    real_killpg = runner.os.killpg
    monkeypatch.setattr(runner.os, "killpg", lambda group_id, sig: None)
    assert runner._group_exists(4242) is True
    monkeypatch.setattr(runner.os, "killpg", real_killpg)


def test_runtime_cleanup_failure_downgrades_execution_to_incomplete(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    real_remove = orchestrator.remove_tree_at

    def fail_runtime(parent_fd, name):
        if name.startswith(".nexcode-runtime-"):
            raise OSError("injected runtime cleanup failure")
        return real_remove(parent_fd, name)

    monkeypatch.setattr(orchestrator, "remove_tree_at", fail_runtime)
    monkeypatch.setattr(orchestrator, "run_tests",
                        lambda _config: run([("tests/test_service.py::test_calculate",
                                              ExecutionStatus.PASSED)]))
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert any("execution runtime cleanup failed" in warning
               for warning in report.baseline_execution.execution_warnings)


def test_report_strings_are_redacted_outside_the_output_path():
    from intelligence.validation_engine.orchestrator import _scrub_report_identifiers
    from intelligence.validation_engine.models import PatchApplicationStatus, ValidationReport
    report = ValidationReport(status=ValidationStatus.INCONCLUSIVE, workspace_status=WorkspaceStatus.CLEANED,
                              patch_status=PatchApplicationStatus.APPLIED,
                              warnings=["fixture used api_key=supersecretvalue during setup"])
    scrubbed = _scrub_report_identifiers(report, run([]), run([]), [])
    assert "supersecretvalue" not in scrubbed.model_dump_json()
    assert "REDACTED" in scrubbed.model_dump_json()


def test_temporary_validation_root_is_scrubbed_from_reports(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def fake_run(config):
        root = Path(config.repository_root)
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)]).model_copy(
            update={"stdout": f"root={root} parent={root.parent} workspace={root}"})

    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True, include_raw_output=True))
    serialized = report.model_dump_json()
    assert "nexcode-validation-" not in serialized
    assert "<temporary-workspace>" in serialized
    assert "<repository>" in serialized

# --------------------------------------------------------------------------------------
# Mandatory fix 1: execution is bound to the verified workspace descriptor
# --------------------------------------------------------------------------------------


def test_execution_binding_rejects_a_replaced_workspace(tmp_path):
    import intelligence.validation_engine.orchestrator as orchestrator
    root = tmp_path.resolve()
    workspace = root / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "app" / "service.py").write_text("VALUE = 1\n")
    other = root / "other"
    (other / "app").mkdir(parents=True)
    (other / "app" / "service.py").write_text("VALUE = 2\n")
    config = TestExecutionRequest(repository_root=str(workspace), test_paths=["app/service.py"],
                                  framework=TestFramework.PYTEST)
    original_fd = orchestrator.open_directory_fd(workspace)
    try:
        os.rename(workspace, root / "held")
        os.rename(other, workspace)
        result = orchestrator._run_sanitized(config, workspace, root, False, original_fd)
    finally:
        os.close(original_fd)
    assert result.status is ExecutionStatus.INCOMPLETE
    assert any("identity could not be established" in warning for warning in result.execution_warnings)
    assert result.process_group_cleanup_complete is False


def test_workspace_replacement_between_manifest_check_and_execution_is_not_verified(tmp_path,
                                                                                  monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    seen, state = [], {"armed": False, "swapped": False}
    real_open = orchestrator.open_directory_fd

    def fake_run(config):
        seen.append(config)
        state["armed"] = True
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)])

    def swap_then_open(path):
        path = Path(path)
        if state["armed"] and not state["swapped"] and path.name.startswith("patched-"):
            state["swapped"] = True
            prepared = path.parent / "prepared-tree"
            (prepared / "app").mkdir(parents=True)
            (prepared / "app" / "service.py").write_text("def calculate(value):\n    return value + 5\n")
            os.rename(path, path.parent / "patched-original")
            os.rename(prepared, path)
        return real_open(path)

    monkeypatch.setattr(orchestrator, "open_directory_fd", swap_then_open)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.status is not ValidationStatus.VERIFIED
    assert len(seen) == 1, "patched tests must not execute against a replaced workspace"

# --------------------------------------------------------------------------------------
# Mandatory fix 2: runtime directories are descriptor-relative
# --------------------------------------------------------------------------------------


def test_runtime_directories_are_created_relative_to_the_pinned_descriptor(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    observed = []
    real_mkdir = os.mkdir

    def track_mkdir(path, mode=0o777, *, dir_fd=None):
        observed.append((path, mode, dir_fd))
        return real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(orchestrator.os, "mkdir", track_mkdir)
    # require_secure_fs() checks membership of the os functions, so the wrapper
    # has to remain a supported dir_fd operation for this probe to run at all.
    monkeypatch.setattr(orchestrator.os, "supports_dir_fd", set(os.supports_dir_fd) | {track_mkdir})
    monkeypatch.setattr(orchestrator, "run_tests",
                        lambda _config: run([("tests/test_service.py::test_calculate",
                                              ExecutionStatus.PASSED)]))
    validate_behavior(_request(tmp_path, repair, execute=True))
    runtime = [entry for entry in observed if entry[0] in {"home", "tmpdir", "temp", "tmp"}]
    assert len(runtime) == 8, "four runtime directories for each of the two executions"
    assert all(entry[2] is not None for entry in runtime), "every runtime mkdir must be dir_fd relative"
    assert all(entry[1] == 0o700 for entry in runtime)


def test_runtime_creation_detects_path_substitution(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    seen, state = [], {"workspace": None, "armed": False, "swapped": False}
    real_open = orchestrator.open_directory_fd
    real_create = orchestrator.create_directory_at

    def fake_run(config):
        seen.append(config)
        if len(seen) == 1:
            state["armed"] = True
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)])

    def track_open(path):
        state["workspace"] = Path(path)
        return real_open(path)

    def create_then_swap(parent_fd, prefix):
        name, descriptor = real_create(parent_fd, prefix)
        workspace = state["workspace"]
        if (state["armed"] and not state["swapped"] and workspace is not None
                and workspace.name.startswith("patched-")):
            state["swapped"] = True
            decoy = workspace.parent / "decoy-tree"
            decoy.mkdir()
            os.rename(workspace, workspace.parent / "patched-held")
            workspace.symlink_to(decoy, target_is_directory=True)
        return name, descriptor

    monkeypatch.setattr(orchestrator, "open_directory_fd", track_open)
    monkeypatch.setattr(orchestrator, "create_directory_at", create_then_swap)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert len(seen) == 1, "patched tests must not execute after a path substitution"

# --------------------------------------------------------------------------------------
# Mandatory fix 3: patched integrity is verified after execution
# --------------------------------------------------------------------------------------


def _patched_run_that(fake_baseline, fake_patched):
    calls = []

    def fake_run(config):
        calls.append(config)
        if len(calls) == 1:
            return fake_baseline(Path(config.repository_root))
        return fake_patched(Path(config.repository_root))

    return fake_run, calls


def test_patched_workspace_modification_during_execution_prevents_verification(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def baseline(_root):
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)])

    def patched(root):
        (root / "app" / "service.py").write_text("def calculate(value):\n    return value + 3\n")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
                   status=ExecutionStatus.PASSED)

    fake_run, calls = _patched_run_that(baseline, patched)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert len(calls) == 2
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert any("changed or disappeared" in warning and "app/service.py" in warning
               for warning in report.warnings)
    assert GENERATED_ARTIFACTS_POLICY in report.limitations


def test_patched_workspace_deletion_during_execution_prevents_verification(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def baseline(_root):
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)])

    def patched(root):
        (root / "app" / "service.py").unlink()
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
                   status=ExecutionStatus.PASSED)

    fake_run, _calls = _patched_run_that(baseline, patched)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert any("changed or disappeared" in warning and "app/service.py" in warning
               for warning in report.warnings)


def test_unexpected_files_created_during_execution_prevent_verification(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def baseline(_root):
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)])

    def patched(root):
        (root / "tests" / "test_injected.py").write_text("def test_always_passes():\n    assert True\n")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
                   status=ExecutionStatus.PASSED)

    fake_run, _calls = _patched_run_that(baseline, patched)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert any("not documented test artifacts" in warning and "tests/test_injected.py" in warning
               for warning in report.warnings)


@pytest.mark.parametrize("path", [".pytest_cache/v/cache/lastfailed", ".mypy_cache/3.13/cache.json",
                                  ".coverage", "htmlcov/index.html"])
def test_documented_test_artifacts_are_accepted(path):
    assert _is_generated_artifact(path) is True


@pytest.mark.parametrize("path", ["app/__pycache__/m.cpython-313.pyc", "module.pyc", "module.pyo",
                                  "module.pyd", "__pycache__/empty", "app/__pycache__"])
def test_bytecode_is_never_accepted_as_an_artifact(path):
    """PYTHONDONTWRITEBYTECODE=1 means any bytecode is interference, not routine output."""
    assert _is_generated_artifact(path) is False


@pytest.mark.parametrize("path", ["tests/test_injected.py", "conftest.py", "app/service.py",
                                  "pytest.ini", "sitecustomize.py"])
def test_arbitrary_new_files_are_not_artifacts(path):
    assert _is_generated_artifact(path) is False


def test_documented_artifacts_do_not_prevent_verification(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def baseline(_root):
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)])

    def patched(root):
        (root / ".pytest_cache" / "v" / "cache").mkdir(parents=True)
        (root / ".coverage").write_text("coverage-data")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
                   status=ExecutionStatus.PASSED)

    fake_run, _calls = _patched_run_that(baseline, patched)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.VERIFIED
    assert not any("changed or disappeared" in warning for warning in report.warnings)
    assert not any("not documented test artifacts" in warning for warning in report.warnings)


def test_generated_bytecode_prevents_verification(tmp_path, monkeypatch):
    """A run that writes bytecode cannot be verified even though pytest may do so normally."""
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)

    def baseline(_root):
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)])

    def patched(root):
        (root / "__pycache__").mkdir()
        (root / "__pycache__" / "generated.pyc").write_bytes(b"cache")
        return run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
                   status=ExecutionStatus.PASSED)

    fake_run, _calls = _patched_run_that(baseline, patched)
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert any("not documented test artifacts" in warning and "__pycache__" in warning
               for warning in report.warnings)


def test_execution_descriptors_are_closed_after_success_and_failure(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    tracked, closed = [], []
    real_create = orchestrator.create_directory_at
    real_dup, real_close = os.dup, os.close

    def track_create(parent_fd, prefix):
        name, descriptor = real_create(parent_fd, prefix)
        tracked.append(descriptor)
        return name, descriptor

    def track_dup(fd):
        duplicate = real_dup(fd)
        if fd in tracked:
            tracked.append(duplicate)
        return duplicate

    def track_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(orchestrator, "create_directory_at", track_create)
    monkeypatch.setattr(orchestrator.os, "dup", track_dup)
    monkeypatch.setattr(orchestrator.os, "close", track_close)

    results = iter([
        run([("tests/test_service.py::test_calculate", ExecutionStatus.FAILED)]),
        run([("tests/test_service.py::test_calculate", ExecutionStatus.PASSED)],
            status=ExecutionStatus.PASSED),
    ])
    monkeypatch.setattr(orchestrator, "run_tests", lambda _config: next(results))
    report = validate_behavior(_request(tmp_path, repair, execute=True))
    assert report.status is ValidationStatus.VERIFIED
    assert tracked and set(tracked) <= set(closed)

    tracked.clear(); closed.clear()
    monkeypatch.setattr(orchestrator, "run_tests",
                        lambda _config: (_ for _ in ()).throw(OSError("launch failed")))
    failed = validate_behavior(_request(tmp_path, repair, execute=True))
    assert failed.status is ValidationStatus.INCONCLUSIVE
    assert tracked and set(tracked) <= set(closed)
