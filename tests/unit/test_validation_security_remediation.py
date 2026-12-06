from __future__ import annotations

import os
import stat
import subprocess
import sys
import ctypes
import errno
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from intelligence.execution_engine import (ExecutionStatus, TestExecutionRequest, TestRunResult,
                                           TestRunSummary, run_tests)
from intelligence.execution_engine import runner as execution_runner
from intelligence.execution_engine.models import TestCaseExecutionResult
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import (ComparisonStatus, ValidationRequest, ValidationStatus,
                                             WorkspaceLimits, WorkspaceStatus, compare_runs,
                                             validate_behavior)
from intelligence.validation_engine.applier import PatchApplicationError, apply_patch
from intelligence.validation_engine.orchestrator import _choose_temp_base
from intelligence.validation_engine.workspace import (WorkspaceChangedError, WorkspaceCleanupError,
                                                      WorkspaceError, WorkspaceMetadataError,
                                                      EXCLUDED_DIRS, EXCLUSION_POLICY, build_tree_manifest,
                                                      copy_repository, create_directory_at, remove_tree_at)
from repair_helpers import make_context, make_patch


def _execution_result(*, ids=("case",), statuses=(ExecutionStatus.FAILED,), selected=None,
                      summary_total=None, summary_failed=None, **updates):
    rows = [TestCaseExecutionResult(test_id=test_id, status=status)
            for test_id, status in zip(ids, statuses)]
    total = len(rows) if summary_total is None else summary_total
    failed = sum(row.status is ExecutionStatus.FAILED for row in rows) if summary_failed is None else summary_failed
    passed = total - failed
    value = TestRunResult(
        execution_id="result", status=ExecutionStatus.FAILED if failed else ExecutionStatus.PASSED,
        summary=TestRunSummary(total=total, passed=passed, failed=failed, errors=0,
                               skipped=0, cancelled=0, not_run=0),
        test_results=rows, duration_seconds=0,
        selected_test_count=len(rows) if selected is None else selected,
    )
    return value.model_copy(update=updates)


def _set_test_xattr(path: Path, name: str = "user.nexcode_review", value: bytes = b"metadata"):
    """Attach one xattr for an adversarial test using the host's native API."""
    library = ctypes.CDLL(None, use_errno=True)
    function = library.fsetxattr
    if sys.platform == "darwin":
        function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
                             ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
        arguments = (name.encode(), ctypes.create_string_buffer(value), len(value), 0, 0)
    elif sys.platform.startswith("linux"):
        function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
                             ctypes.c_size_t, ctypes.c_int]
        arguments = (name.encode(), ctypes.create_string_buffer(value), len(value), 0)
    else:
        pytest.skip("native extended-attribute test helper is unavailable")
    function.restype = ctypes.c_int
    flags = os.O_RDONLY | (os.O_DIRECTORY if path.is_dir() else 0)
    descriptor = os.open(path, flags)
    try:
        if function(descriptor, *arguments) != 0:
            error = ctypes.get_errno()
            if error in {errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP), errno.EPERM}:
                pytest.skip("filesystem does not permit this extended-attribute test")
            raise OSError(error, os.strerror(error))
    finally:
        os.close(descriptor)


def _add_test_acl(path: Path):
    if sys.platform == "darwin":
        subprocess.run(["/bin/chmod", "+a", "everyone allow read", str(path)], check=True,
                       capture_output=True)
    elif sys.platform.startswith("linux"):
        setfacl = shutil.which("setfacl")
        if not setfacl:
            pytest.skip("setfacl is unavailable")
        identity = "u:65534:r-x" if path.is_dir() else "u:65534:r--"
        subprocess.run([setfacl, "-m", identity, str(path)], check=True, capture_output=True)
    else:
        pytest.skip("ACL test helper is unavailable")


def _add_inheritable_test_acl(path: Path):
    if sys.platform == "darwin":
        subprocess.run(["/bin/chmod", "+a", "everyone allow read,file_inherit,directory_inherit", str(path)],
                       check=True, capture_output=True)
    elif sys.platform.startswith("linux"):
        setfacl = shutil.which("setfacl")
        if not setfacl:
            pytest.skip("setfacl is unavailable")
        subprocess.run([setfacl, "-d", "-m", "u:65534:r-x", str(path)], check=True,
                       capture_output=True)
    else:
        pytest.skip("ACL inheritance test helper is unavailable")


def test_environment_paths_inside_source_are_rejected_before_workspace(tmp_path, monkeypatch):
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST,
                                  environment={"HOME": str(tmp_path)})
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    import intelligence.validation_engine.orchestrator as orchestrator
    called = []
    real_create = orchestrator.create_directory_at

    def track_create(parent_fd, prefix):
        called.append(prefix)
        return real_create(parent_fd, prefix)

    monkeypatch.setattr("intelligence.validation_engine.orchestrator.create_directory_at", track_create)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert not called


def test_tmpdir_temp_and_tmp_inside_source_are_rejected(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    for key in ("TMPDIR", "TEMP", "TMP"):
        config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                      framework=TestFramework.PYTEST, environment={key: str(tmp_path)})
        request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                    execute_tests=True, execution_authorized=True, execution=config)
        report = validate_behavior(request)
        assert report.status is ValidationStatus.BLOCKED
        assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_path_environment_cannot_include_original_repository(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST,
                                  environment={"PATH": str(tmp_path)})
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED


def test_explicit_temporary_base_inside_source_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        _choose_temp_base(str(tmp_path), tmp_path.resolve())


@pytest.mark.parametrize("replace_parent", [False, True])
def test_temp_base_or_parent_replacement_after_validation_fails_closed(tmp_path, monkeypatch, replace_parent):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    parent = tmp_path.parent / f"temp-parent-{tmp_path.name}"
    base = parent / "base" if replace_parent else parent
    base.mkdir(parents=True)
    moved = parent.with_name(parent.name + "-moved")
    request = ValidationRequest(
        repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
        temporary_base_directory=str(base),
    )
    real_validate = orchestrator.validate_patch

    def replace_after_open(*args, **kwargs):
        result = real_validate(*args, **kwargs)
        if replace_parent:
            parent.rename(moved)
            parent.symlink_to(tmp_path, target_is_directory=True)
        else:
            base.rename(moved)
            base.symlink_to(tmp_path, target_is_directory=True)
        return result

    monkeypatch.setattr(orchestrator, "validate_patch", replace_after_open)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED
    assert not list(tmp_path.glob("nexcode-validation-*"))
    if replace_parent:
        parent.unlink()
    else:
        base.unlink()
    moved_path = moved / "base" if replace_parent else moved
    if moved_path.exists():
        import shutil
        shutil.rmtree(moved_path)


def test_temp_base_descriptor_unavailable_fails_closed(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    base = tmp_path.parent / f"temp-unavailable-{tmp_path.name}"
    base.mkdir()
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                temporary_base_directory=str(base))
    monkeypatch.setattr(orchestrator, "open_trusted_directory_fd",
                        lambda _path: (_ for _ in ()).throw(WorkspaceError("descriptor support unavailable")))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED
    assert list(base.iterdir()) == []


def test_temporary_base_with_other_user_writable_parent_is_rejected(tmp_path):
    from intelligence.validation_engine.orchestrator import _open_verified_temp_base
    base = tmp_path / "unsafe-base"
    base.mkdir(mode=0o777)
    base.chmod(0o777)
    with pytest.raises(WorkspaceError, match="writable by untrusted"):
        _open_verified_temp_base(base.resolve(), (tmp_path / "repo"))


def test_tree_manifest_is_sorted_and_matches_independent_copy(tmp_path):
    source = tmp_path / "repo"; source.mkdir()
    (source / "z.txt").write_text("z")
    (source / "a").mkdir()
    (source / "a" / "b.txt").write_text("b")
    destination = tmp_path / "copy"; destination.mkdir()
    limits = WorkspaceLimits()
    copy_repository(source, destination, limits)
    source_manifest = build_tree_manifest(source, limits)
    copy_manifest = build_tree_manifest(destination, limits)
    assert source_manifest == tuple(sorted(source_manifest))
    assert source_manifest == copy_manifest
    assert all(len(digest) == 64
               for _path, kind, _permissions, _uid, _gid, digest in source_manifest if kind == "file")
    assert all(uid == os.geteuid() for _path, _kind, _permissions, uid, _gid, _digest in source_manifest)
    assert all(gid >= 0 for _path, _kind, _permissions, _uid, gid, _digest in source_manifest)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative copy is POSIX-only")
def test_file_permission_bits_are_part_of_the_manifest(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    file_path = source / "tool.py"
    file_path.write_text("print('ok')\n")
    file_path.chmod(0o644)
    limits = WorkspaceLimits()

    read_write_manifest = build_tree_manifest(source, limits)
    file_path.chmod(0o755)
    executable_manifest = build_tree_manifest(source, limits)
    assert executable_manifest != read_write_manifest

    file_path.chmod(0o444)
    read_only_manifest = build_tree_manifest(source, limits)
    assert read_only_manifest != executable_manifest

    file_path.chmod(0o640)
    write_only_manifest = build_tree_manifest(source, limits)
    assert write_only_manifest != read_only_manifest


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative copy is POSIX-only")
def test_directory_permission_bits_are_part_of_the_manifest(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    child = source / "assets"
    child.mkdir()
    (child / "data.txt").write_text("data")
    child.chmod(0o755)
    limits = WorkspaceLimits()
    public_manifest = build_tree_manifest(source, limits)
    child.chmod(0o550)
    restricted_manifest = build_tree_manifest(source, limits)
    assert restricted_manifest != public_manifest
    child.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative copy is POSIX-only")
def test_copies_preserve_safe_file_and_directory_modes_for_both_workspaces(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    source.chmod(0o750)
    app = source / "app"
    app.mkdir()
    executable = app / "tool.py"
    executable.write_text("print('ok')\n")
    executable.chmod(0o751)
    read_only = app / "readonly.txt"
    read_only.write_text("read only\n")
    read_only.chmod(0o440)
    app.chmod(0o550)
    baseline = tmp_path / "baseline"
    patched = tmp_path / "patched"
    baseline.mkdir(mode=0o700)
    patched.mkdir(mode=0o700)

    copy_repository(source, baseline, WorkspaceLimits())
    copy_repository(source, patched, WorkspaceLimits())

    for copy in (baseline, patched):
        assert stat.S_IMODE(copy.stat().st_mode) == 0o750
        assert stat.S_IMODE((copy / "app").stat().st_mode) == 0o550
        assert stat.S_IMODE((copy / "app" / "tool.py").stat().st_mode) == 0o751
        assert stat.S_IMODE((copy / "app" / "readonly.txt").stat().st_mode) == 0o440
    assert build_tree_manifest(source, WorkspaceLimits()) == build_tree_manifest(baseline, WorkspaceLimits())
    assert build_tree_manifest(source, WorkspaceLimits()) == build_tree_manifest(patched, WorkspaceLimits())

    # Restore writability for test fixture cleanup.
    for copy in (baseline, patched):
        (copy / "app").chmod(0o700)
        copy.chmod(0o700)
    app.chmod(0o700)
    source.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative copy is POSIX-only")
def test_special_permission_bits_are_normalized_and_never_copied(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    child = source / "sticky"
    child.mkdir()
    file_path = child / "program"
    file_path.write_text("data")
    os.chmod(file_path, 0o4751)
    os.chmod(child, 0o1755)
    destination = tmp_path / "copy"
    destination.mkdir(mode=0o700)

    copy_repository(source, destination, WorkspaceLimits())

    assert stat.S_IMODE((destination / "sticky" / "program").stat().st_mode) == (
        stat.S_IMODE(file_path.stat().st_mode) & 0o777
    )
    assert stat.S_IMODE((destination / "sticky").stat().st_mode) == (
        stat.S_IMODE(child.stat().st_mode) & 0o777
    )
    assert stat.S_IMODE((destination / "sticky" / "program").stat().st_mode) & 0o7000 == 0
    assert stat.S_IMODE((destination / "sticky").stat().st_mode) & 0o7000 == 0
    source_manifest = build_tree_manifest(source, WorkspaceLimits())
    copy_manifest = build_tree_manifest(destination, WorkspaceLimits())
    source_file_mode = next(entry[2] for entry in source_manifest if entry[0] == "sticky/program")
    copied_file_mode = next(entry[2] for entry in copy_manifest if entry[0] == "sticky/program")
    source_directory_mode = next(entry[2] for entry in source_manifest if entry[0] == "sticky")
    copied_directory_mode = next(entry[2] for entry in copy_manifest if entry[0] == "sticky")
    assert source_file_mode == stat.S_IMODE(file_path.stat().st_mode)
    assert copied_file_mode & 0o7000 == 0
    assert copied_directory_mode & 0o7000 == 0
    if source_file_mode & 0o7000 or source_directory_mode & 0o7000:
        assert source_manifest != copy_manifest
    child.chmod(0o700)
    (destination / "sticky").chmod(0o700)
    destination.chmod(0o700)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
def test_acl_on_source_file_is_rejected_as_inconclusive_metadata(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    target = source / "module.py"
    target.write_text("value = 1\n")
    _add_test_acl(target)
    with pytest.raises(WorkspaceMetadataError, match="ACL|extended attributes"):
        build_tree_manifest(source, WorkspaceLimits())


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
def test_acl_on_source_directory_is_rejected_as_inconclusive_metadata(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    child = source / "package"
    child.mkdir()
    (child / "module.py").write_text("value = 1\n")
    _add_test_acl(child)
    with pytest.raises(WorkspaceMetadataError, match="ACL|extended attributes"):
        build_tree_manifest(source, WorkspaceLimits())


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
@pytest.mark.parametrize("entry_kind", ["file", "directory"])
def test_extended_attributes_on_source_entries_are_rejected(tmp_path, entry_kind):
    source = tmp_path / "repo"
    source.mkdir()
    entry = source / "entry"
    if entry_kind == "directory":
        entry.mkdir()
        (entry / "module.py").write_text("value = 1\n")
    else:
        entry.write_text("value = 1\n")
    _set_test_xattr(entry)
    with pytest.raises(WorkspaceMetadataError, match="extended attributes"):
        build_tree_manifest(source, WorkspaceLimits())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux file capabilities use security.capability")
def test_linux_security_capability_is_rejected_when_supported(tmp_path):
    setcap = shutil.which("setcap")
    if not setcap:
        pytest.skip("setcap is unavailable")
    source = tmp_path / "repo"
    source.mkdir()
    executable = source / "tool"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    completed = subprocess.run([setcap, "cap_net_bind_service=+ep", str(executable)],
                               capture_output=True)
    if completed.returncode:
        pytest.skip("filesystem or process cannot set Linux file capabilities")
    with pytest.raises(WorkspaceMetadataError, match="extended attributes"):
        build_tree_manifest(source, WorkspaceLimits())


def test_inherited_workspace_metadata_is_rejected_and_created_directory_cleaned(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    parent = tmp_path / "parent"
    parent.mkdir()
    parent_fd = workspace.open_directory_fd(parent)
    monkeypatch.setattr(workspace, "assert_no_unsupported_metadata",
                        lambda _fd: (_ for _ in ()).throw(WorkspaceMetadataError("inherited metadata")))
    with pytest.raises(WorkspaceMetadataError, match="inherited metadata"):
        create_directory_at(parent_fd, "workspace-")
    assert list(parent.iterdir()) == []
    os.close(parent_fd)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
def test_actual_inherited_acl_on_workspace_parent_is_rejected(tmp_path):
    import intelligence.validation_engine.workspace as workspace
    parent = tmp_path / "acl-parent"
    parent.mkdir()
    _add_inheritable_test_acl(parent)
    parent_fd = workspace.open_directory_fd(parent)
    try:
        with pytest.raises(WorkspaceMetadataError):
            create_directory_at(parent_fd, "workspace-")
        assert list(parent.iterdir()) == []
    finally:
        os.close(parent_fd)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
def test_acl_on_temporary_base_is_rejected_before_workspace_creation(tmp_path):
    from intelligence.validation_engine.orchestrator import _open_verified_temp_base
    base = tmp_path / "acl-temp-base"
    base.mkdir()
    _add_test_acl(base)
    with pytest.raises(WorkspaceMetadataError):
        _open_verified_temp_base(base.resolve(), tmp_path / "repo")


def test_patch_replacement_rejects_metadata_it_cannot_preserve(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    patch = make_patch(repair)
    target = tmp_path / patch.files[0].file_path
    original = target.read_bytes()
    _set_test_xattr(target)
    expected_hashes = {patch.files[0].file_path: __import__("hashlib").sha256(original).hexdigest()}
    with pytest.raises(PatchApplicationError):
        apply_patch(patch, tmp_path, expected_hashes)
    assert target.read_bytes() == original
    with pytest.raises(WorkspaceMetadataError):
        build_tree_manifest(tmp_path, WorkspaceLimits())


def test_unsupported_metadata_inspection_is_inconclusive_not_absence(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    monkeypatch.setattr(workspace, "_metadata_functions",
                        lambda: (_ for _ in ()).throw(WorkspaceMetadataError("inspection unsupported")))
    report = orchestrator.validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative copy is POSIX-only")
def test_permission_mismatch_aborts_validation_before_patch_application(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    source_file = tmp_path / "app" / "service.py"
    source_file.chmod(0o644)
    real_copy = orchestrator.copy_repository
    calls = 0
    applied = []

    def copy_then_change_mode(source, destination, limits, **kwargs):
        nonlocal calls
        result = real_copy(source, destination, limits, **kwargs)
        calls += 1
        if calls == 1:
            (destination / "app" / "service.py").chmod(0o755)
        return result

    monkeypatch.setattr(orchestrator, "copy_repository", copy_then_change_mode)
    monkeypatch.setattr(orchestrator, "apply_patch", lambda *_args, **_kwargs: applied.append(True))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "not_attempted"
    assert not applied


def test_common_directory_names_and_nested_sources_are_copied_and_manifested(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    paths = ("build/src/app.py", "dist/assets/data.txt", "node_modules/pkg/index.js",
             "nested/build/important.py", ".nexcode-validation-generated/result.json")
    for relative in paths:
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(relative)
    destination = tmp_path / "copy"
    destination.mkdir()

    copy_repository(source, destination, WorkspaceLimits())

    source_manifest = build_tree_manifest(source, WorkspaceLimits())
    copied_manifest = build_tree_manifest(destination, WorkspaceLimits())
    assert source_manifest == copied_manifest
    assert not EXCLUDED_DIRS
    assert EXCLUSION_POLICY == "No repository directories are excluded from copying or manifests."
    for relative in paths:
        assert (destination / relative).read_text() == relative
        assert any(entry[0] == relative for entry in source_manifest)

    if hasattr(os, "mkfifo"):
        fifo_source = source / "build" / "src" / "fifo"
        os.mkfifo(fifo_source)
        fifo_destination = tmp_path / "copy-with-fifo"
        fifo_destination.mkdir()
        with pytest.raises(WorkspaceError, match="unsupported"):
            copy_repository(source, fifo_destination, WorkspaceLimits())


def test_public_report_discloses_no_source_directory_exclusions(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    report = validate_behavior(request)
    assert EXCLUSION_POLICY in report.limitations


def test_copy_source_change_between_copies_aborts_before_patch_application(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    source_test = tmp_path / "tests" / "test_service.py"
    source_test.write_text("def test_before(): pass\n")
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    real_copy = orchestrator.copy_repository
    copy_count = 0
    applied = []

    def copy_then_change(*args, **kwargs):
        nonlocal copy_count
        result = real_copy(*args, **kwargs)
        copy_count += 1
        if copy_count == 1:
            source_test.write_text("def test_after(): pass\n")
        return result

    monkeypatch.setattr(orchestrator, "copy_repository", copy_then_change)
    monkeypatch.setattr(orchestrator, "apply_patch", lambda *_args, **_kwargs: applied.append(True))
    report = validate_behavior(request)
    assert copy_count == 2
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "not_attempted"
    assert not applied
    assert report.workspace_status is WorkspaceStatus.CLEANED


def test_patch_application_changes_only_patched_copy_after_manifest_match(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    source_file = tmp_path / "app" / "service.py"
    source_file.chmod(0o751)
    real_apply = orchestrator.apply_patch
    observations = []

    def verify_baseline_unchanged(patch, patched_copy, original_hashes):
        baseline_copy = next(patched_copy.parent.glob("baseline-*"))
        baseline_file = baseline_copy / "app" / "service.py"
        before = baseline_file.read_bytes()
        real_apply(patch, patched_copy, original_hashes)
        observations.append((before, baseline_file.read_bytes(),
                             (patched_copy / "app" / "service.py").read_bytes(),
                             stat.S_IMODE(baseline_file.stat().st_mode),
                             stat.S_IMODE((patched_copy / "app" / "service.py").stat().st_mode)))

    monkeypatch.setattr(orchestrator, "apply_patch", verify_baseline_unchanged)
    report = validate_behavior(request)
    assert report.patch_status.value == "applied"
    before, baseline_after, patched_after, baseline_mode, patched_mode = observations[0]
    assert baseline_after == before
    assert patched_after != before
    assert baseline_mode == 0o751
    assert patched_mode == 0o751


def test_copy_instability_is_inconclusive_and_never_applies_patch(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    monkeypatch.setattr(orchestrator, "copy_repository",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            WorkspaceChangedError("source changed")))
    applied = []
    monkeypatch.setattr(orchestrator, "apply_patch", lambda *_args, **_kwargs: applied.append(True))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "not_attempted"
    assert not applied


@pytest.mark.parametrize("change", ["add", "remove", "rename"])
def test_copy_detects_directory_namespace_changes_and_cleans_partial_copy(tmp_path, monkeypatch, change):
    import intelligence.validation_engine.workspace as workspace
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    (source / "a.txt").write_text("a")
    (source / "b.txt").write_text("b")
    real_write = workspace._write_all
    changed = False

    def mutate_after_copy(fd, data):
        nonlocal changed
        real_write(fd, data)
        if not changed and (change == "add" or fd >= 0):
            # For add, mutate on the last copied file so the final namespace
            # re-enumeration is what detects the race. Other cases mutate before
            # the copier reaches the affected entry.
            if change == "add" and data != b"b":
                return
            changed = True
            if change == "add":
                (source / "c.txt").write_text("c")
            elif change == "remove":
                (source / "b.txt").unlink()
            else:
                (source / "b.txt").rename(source / "c.txt")

    monkeypatch.setattr(workspace, "_write_all", mutate_after_copy)
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits())
    assert changed
    assert list(destination.iterdir()) == []


def test_inherited_temp_variables_are_ignored_and_copies_get_private_runtime_dirs(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    for key in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(key, str(tmp_path))
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    seen = []
    def fake_run(execution):
        seen.append(execution)
        for key in ("HOME", "TMPDIR", "TEMP", "TMP"):
            (Path(execution.environment[key]) / "probe.txt").write_text("workspace")
        return _execution_result()
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(request)
    assert len(seen) == 2
    assert seen[0].repository_root != seen[1].repository_root
    for execution in seen:
        assert str(tmp_path) not in execution.environment["PATH"]
        for key in ("HOME", "TMPDIR", "TEMP", "TMP"):
            value = os.path.realpath(execution.environment[key])
            assert value.startswith(os.path.realpath(execution.repository_root) + os.sep)
            assert not value.startswith(os.path.realpath(tmp_path) + os.sep)
    assert not list(tmp_path.glob("probe.txt"))
    assert report.status is ValidationStatus.UNCHANGED


def test_copy_rejects_hardlinks_fifos_and_special_entries(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    first = source / "one"; first.write_text("one")
    os.link(first, source / "two")
    with pytest.raises(WorkspaceError, match="hard-linked"):
        copy_repository(source, destination, WorkspaceLimits())

    (source / "two").unlink(); first.unlink()
    if hasattr(os, "mkfifo"):
        os.mkfifo(source / "pipe")
        with pytest.raises(WorkspaceError, match="unsupported"):
            copy_repository(source, destination, WorkspaceLimits())


def test_copy_rejects_directory_symlink_substitution(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    switch = source / "switch"; switch.mkdir()
    (switch / "safe.txt").write_text("safe")
    outside = tmp_path / "outside"; outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    real_open = workspace.os.open
    substituted = False
    def race_open(path, flags, *args, **kwargs):
        nonlocal substituted
        if path == "switch" and kwargs.get("dir_fd") is not None and not substituted:
            substituted = True
            switch.rename(source / "switch-old")
            switch.symlink_to(outside, target_is_directory=True)
        return real_open(path, flags, *args, **kwargs)
    monkeypatch.setattr(workspace.os, "open", race_open)
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits())
    assert not (destination / "switch/secret.txt").exists()
    assert (outside / "secret.txt").read_text() == "secret"


def test_regular_copy_is_independent_and_leaves_source_unchanged(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    original = source / "file.txt"; original.write_text("source")
    source_inode = original.stat().st_ino
    copy_repository(source, destination, WorkspaceLimits())
    copied = destination / "file.txt"
    assert copied.stat().st_ino != source_inode
    copied.write_text("patched")
    assert original.read_text() == "source"


def test_copy_rejects_symlink_destination(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    (source / "file").write_text("source")
    outside = tmp_path / "outside"; outside.mkdir()
    destination = tmp_path / "destination"
    destination.symlink_to(outside, target_is_directory=True)
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits())
    assert not (outside / "file").exists()


def test_copy_enforces_entry_and_depth_limits_with_iterative_walk(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    (source / "empty-a").mkdir(); (source / "empty-b").mkdir()
    with pytest.raises(WorkspaceError, match="entry limit"):
        copy_repository(source, destination, WorkspaceLimits(max_entries=1))

    nested = source / "a" / "b" / "c"
    nested.mkdir(parents=True)
    with pytest.raises(WorkspaceError, match="depth"):
        copy_repository(source, destination, WorkspaceLimits(max_depth=2))


def test_copy_enforces_streaming_byte_limits_and_detects_growth(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    source = tmp_path / "source"; source.mkdir()
    destination = tmp_path / "destination"; destination.mkdir()
    (source / "one").write_bytes(b"123")
    (source / "two").write_bytes(b"456")
    with pytest.raises(WorkspaceError, match="byte limit"):
        copy_repository(source, destination, WorkspaceLimits(max_total_bytes=5))

    (source / "two").unlink()
    file_path = source / "one"
    original_read = workspace.os.read
    changed = False
    def growing_read(fd, amount):
        nonlocal changed
        data = original_read(fd, amount)
        if data and not changed:
            changed = True
            with file_path.open("ab") as stream:
                stream.write(b"x" * 64)
        return data
    monkeypatch.setattr(workspace.os, "read", growing_read)
    with pytest.raises(WorkspaceError):
        copy_repository(source, destination, WorkspaceLimits(max_file_bytes=16))


def test_copy_resource_failure_workspace_is_cleaned(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    (tmp_path / "large.bin").write_bytes(b"x" * 100)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                limits=WorkspaceLimits(max_file_bytes=16))
    locations = []
    real_create = orchestrator.create_directory_at
    def track(parent_fd, prefix):
        name, fd = real_create(parent_fd, prefix)
        if prefix == "nexcode-validation-":
            locations.append((os.dup(parent_fd), name))
        return name, fd
    monkeypatch.setattr(orchestrator, "create_directory_at", track)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert locations
    parent_fd, name = locations[0]
    with pytest.raises(FileNotFoundError):
        os.stat(name, dir_fd=parent_fd)
    os.close(parent_fd)


def test_workspace_cleanup_failure_is_reported_and_blocks_success(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    locations = []
    real_create = orchestrator.create_directory_at
    real_remove = orchestrator.remove_tree_at
    def track(parent_fd, prefix):
        name, fd = real_create(parent_fd, prefix)
        if prefix == "nexcode-validation-":
            locations.append((os.dup(parent_fd), name))
        return name, fd
    monkeypatch.setattr(orchestrator, "create_directory_at", track)
    monkeypatch.setattr(orchestrator, "remove_tree_at",
                        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError()))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.FAILED
    assert report.workspace_status is WorkspaceStatus.CLEANUP_FAILED
    assert report.workspace_orphaned
    assert "cleanup failed" in report.error
    parent_fd, name = locations[0]
    assert os.stat(name, dir_fd=parent_fd)
    real_remove(parent_fd, name)
    os.close(parent_fd)


def test_baseline_workspace_descriptor_closes_if_patched_workspace_creation_fails(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    real_create = orchestrator.create_directory_at
    baseline_fds = []

    def fail_patched(parent_fd, prefix):
        if prefix == "patched-":
            raise WorkspaceError("injected patched workspace creation failure")
        result = real_create(parent_fd, prefix)
        if prefix == "baseline-":
            baseline_fds.append(result[1])
        return result

    monkeypatch.setattr(orchestrator, "create_directory_at", fail_patched)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.BLOCKED
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert baseline_fds
    for descriptor in baseline_fds:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_patch_validation_exception_closes_temporary_base_descriptor(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    real_open = orchestrator.open_trusted_directory_fd
    opened = []

    def capture_open(path):
        descriptor = real_open(path)
        opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(orchestrator, "open_trusted_directory_fd", capture_open)
    monkeypatch.setattr(orchestrator, "validate_patch", lambda *_args: (_ for _ in ()).throw(RuntimeError()))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.FAILED
    assert opened
    for descriptor in opened:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_created_workspace_name_is_retained_and_cleaned_if_boundary_check_fails(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    real_create = orchestrator.create_directory_at
    observed = []

    def capture_root(parent_fd, prefix):
        name, descriptor = real_create(parent_fd, prefix)
        if prefix == "nexcode-validation-":
            observed.append((os.dup(parent_fd), name))
        return name, descriptor

    monkeypatch.setattr(orchestrator, "create_directory_at", capture_root)
    monkeypatch.setattr(orchestrator, "_verify_workspace_boundary",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(WorkspaceError("injected check failure")))
    report = validate_behavior(request)
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert report.status is ValidationStatus.BLOCKED
    parent_fd, name = observed[0]
    with pytest.raises(FileNotFoundError):
        os.stat(name, dir_fd=parent_fd)
    os.close(parent_fd)


def test_remove_tree_at_closes_all_descriptors_when_removal_raises(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    parent = tmp_path / "parent"; parent.mkdir()
    tree = parent / "tree"; (tree / "child").mkdir(parents=True)
    (tree / "child" / "file").write_text("contents")
    parent_fd = workspace.open_directory_fd(parent)
    opened = []
    real_open = workspace.os.open
    real_unlink = workspace.os.unlink

    def capture_open(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if kwargs.get("dir_fd") is not None:
            opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(workspace.os, "open", capture_open)
    monkeypatch.setattr(workspace.os, "unlink",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("injected")))
    with pytest.raises(PermissionError):
        remove_tree_at(parent_fd, "tree")
    assert len(opened) == 2
    for descriptor in opened:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    monkeypatch.setattr(workspace.os, "open", real_open)
    monkeypatch.setattr(workspace.os, "unlink", real_unlink)
    os.close(parent_fd)
    import shutil
    shutil.rmtree(tree)


def test_created_directory_name_is_reported_when_post_create_cleanup_fails(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    parent = tmp_path / "parent"; parent.mkdir()
    parent_fd = workspace.open_directory_fd(parent)
    made = []
    real_mkdir = workspace.os.mkdir
    real_rmdir = workspace.os.rmdir
    real_fstat = workspace.os.fstat
    real_open = workspace.os.open
    opened = []

    def capture_mkdir(name, mode, **kwargs):
        if name.startswith("workspace-"):
            made.append(name)
        return real_mkdir(name, mode, **kwargs)

    def capture_open(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if isinstance(path, str) and path.startswith("workspace-"):
            opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(workspace.os, "mkdir", capture_mkdir)
    monkeypatch.setattr(workspace.os, "open", capture_open)
    monkeypatch.setattr(workspace.os, "fstat", lambda _fd: (_ for _ in ()).throw(OSError("injected fstat")))
    monkeypatch.setattr(workspace.os, "rmdir", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("injected rmdir")))
    with pytest.raises(WorkspaceCleanupError) as error:
        create_directory_at(parent_fd, "workspace-")
    assert error.value.created_name == made[0]
    assert os.stat(made[0], dir_fd=parent_fd)
    assert opened
    monkeypatch.setattr(workspace.os, "fstat", real_fstat)
    for descriptor in opened:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    monkeypatch.setattr(workspace.os, "mkdir", real_mkdir)
    monkeypatch.setattr(workspace.os, "open", real_open)
    monkeypatch.setattr(workspace.os, "rmdir", real_rmdir)
    remove_tree_at(parent_fd, made[0])
    os.close(parent_fd)


def test_orphaned_created_workspace_is_reported_after_cleanup_failure(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    created = []

    def make_then_fail(parent_fd, prefix):
        name = prefix + "orphan-review-test"
        os.mkdir(name, 0o700, dir_fd=parent_fd)
        created.append((os.dup(parent_fd), name))
        raise WorkspaceCleanupError("verification and cleanup failed", name)

    real_remove = orchestrator.remove_tree_at
    monkeypatch.setattr(orchestrator, "create_directory_at", make_then_fail)
    monkeypatch.setattr(orchestrator, "remove_tree_at",
                        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("injected cleanup")))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.FAILED
    assert report.workspace_status is WorkspaceStatus.CLEANUP_FAILED
    assert report.workspace_orphaned
    parent_fd, name = created[0]
    real_remove(parent_fd, name)
    os.close(parent_fd)


def test_patch_rejects_symlink_parent_target_and_special_target(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    patch = make_patch(repair)
    outside = tmp_path / "outside"; outside.mkdir()
    outside_file = outside / "service.py"; outside_file.write_text("original\n")
    workspace = tmp_path / "workspace"; workspace.mkdir()
    (workspace / "app").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PatchApplicationError):
        apply_patch(patch, workspace, {"app/service.py": "0" * 64})
    assert outside_file.read_text() == "original\n"

    (workspace / "app").unlink(); (workspace / "app").mkdir()
    (workspace / "app/service.py").symlink_to(outside_file)
    with pytest.raises(PatchApplicationError):
        apply_patch(patch, workspace, {"app/service.py": "0" * 64})
    assert outside_file.read_text() == "original\n"

    (workspace / "app/service.py").unlink()
    if hasattr(os, "mkfifo"):
        os.mkfifo(workspace / "app/service.py")
        with pytest.raises(PatchApplicationError):
            apply_patch(patch, workspace, {"app/service.py": "0" * 64})
        assert outside_file.read_text() == "original\n"


def test_patch_parent_replaced_after_descriptor_open_still_cannot_escape(tmp_path, monkeypatch):
    import hashlib
    import intelligence.validation_engine.applier as applier
    _, _, _, _, repair = make_context(tmp_path)
    patch = make_patch(repair)
    workspace = tmp_path / "workspace"; workspace.mkdir()
    app = workspace / "app"; app.mkdir()
    target = app / "service.py"; target.write_text("def calculate(value):\n    return value + 1\n")
    outside = tmp_path / "outside"; outside.mkdir()
    outside_target = outside / "service.py"; outside_target.write_text("outside\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    original_open_parent = applier._open_parent
    changed = False
    def swap_after_open(root_fd, components):
        nonlocal changed
        parent = original_open_parent(root_fd, components)
        if not changed:
            changed = True
            app.rename(workspace / "app-held")
            app.symlink_to(outside, target_is_directory=True)
        return parent
    monkeypatch.setattr(applier, "_open_parent", swap_after_open)
    with pytest.raises(PatchApplicationError):
        apply_patch(patch, workspace, {"app/service.py": digest})
    assert outside_target.read_text() == "outside\n"
    assert (workspace / "app-held/service.py").read_text().endswith("return value + 1\n")


def test_patch_target_replaced_after_open_fails_closed(tmp_path, monkeypatch):
    import hashlib
    import intelligence.validation_engine.applier as applier
    _, _, _, _, repair = make_context(tmp_path)
    patch = make_patch(repair)
    workspace = tmp_path / "workspace"; workspace.mkdir()
    app = workspace / "app"; app.mkdir()
    target = app / "service.py"; target.write_text("def calculate(value):\n    return value + 1\n")
    outside = tmp_path / "outside.py"; outside.write_text("outside\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    original_open = applier._open_regular
    replaced = False
    def swap_after_open(parent_fd, name):
        nonlocal replaced
        descriptor = original_open(parent_fd, name)
        if not replaced:
            replaced = True
            target.rename(app / "service-held.py")
            target.symlink_to(outside)
        return descriptor
    monkeypatch.setattr(applier, "_open_regular", swap_after_open)
    with pytest.raises(PatchApplicationError):
        apply_patch(patch, workspace, {"app/service.py": digest})
    assert outside.read_text() == "outside\n"


def test_patch_schema_rejects_absolute_and_traversal_paths(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    for path in ("/tmp/evil", "../../outside", "C:\\outside\\file.py"):
        with pytest.raises(ValidationError):
            make_patch(repair).__class__.model_validate({
                **make_patch(repair).model_dump(),
                "files": [{**make_patch(repair).files[0].model_dump(), "file_path": path}],
            })


def test_comparison_rejects_incomplete_duplicate_and_inconsistent_results():
    one = _execution_result()
    two_selected = one.model_copy(update={"selected_test_count": 2})
    assert compare_runs(two_selected, two_selected).status is ComparisonStatus.INCOMPLETE
    total_mismatch = one.model_copy(update={"summary": TestRunSummary(
        total=2, passed=1, failed=1, errors=0, skipped=0, cancelled=0, not_run=0)})
    assert compare_runs(total_mismatch, total_mismatch).status is ComparisonStatus.INCOMPLETE
    duplicate = one.model_copy(update={"test_results": [*one.test_results, *one.test_results],
                                       "summary": TestRunSummary(total=2, passed=0, failed=2,
                                                                errors=0, skipped=0, cancelled=0, not_run=0),
                                       "selected_test_count": 2})
    assert compare_runs(duplicate, duplicate).status is ComparisonStatus.INCOMPLETE
    inconsistent = one.model_copy(update={"summary": TestRunSummary(
        total=1, passed=1, failed=0, errors=0, skipped=0, cancelled=0, not_run=0)})
    assert compare_runs(inconsistent, inconsistent).status is ComparisonStatus.INCOMPLETE


def _run_with_statuses(rows):
    counts = {status: 0 for status in ExecutionStatus}
    results = []
    for test_id, status in rows:
        counts[status] += 1
        results.append(TestCaseExecutionResult(test_id=test_id, status=status))
    total = len(results)
    failed, errors = counts[ExecutionStatus.FAILED], counts[ExecutionStatus.ERROR]
    if counts[ExecutionStatus.INCOMPLETE] or counts[ExecutionStatus.TIMEOUT]:
        run_status = ExecutionStatus.INCOMPLETE
    elif counts[ExecutionStatus.CANCELLED]:
        run_status = ExecutionStatus.CANCELLED
    elif counts[ExecutionStatus.NOT_RUN]:
        run_status = ExecutionStatus.NOT_RUN
    elif failed or errors:
        run_status = ExecutionStatus.FAILED
    elif counts[ExecutionStatus.SKIPPED] and not counts[ExecutionStatus.PASSED]:
        run_status = ExecutionStatus.SKIPPED
    else:
        run_status = ExecutionStatus.PASSED
    return TestRunResult(
        execution_id="transition-run", status=run_status,
        summary=TestRunSummary(total=total, passed=counts[ExecutionStatus.PASSED], failed=failed,
                               errors=errors, skipped=counts[ExecutionStatus.SKIPPED],
                               cancelled=counts[ExecutionStatus.CANCELLED],
                               not_run=(counts[ExecutionStatus.NOT_RUN] + counts[ExecutionStatus.TIMEOUT]
                                        + counts[ExecutionStatus.INCOMPLETE])),
        test_results=results, duration_seconds=0, selected_test_count=total,
    )


def test_resolving_failure_while_passing_test_becomes_skipped_or_errors_is_not_verified():
    baseline = _run_with_statuses([
        ("target", ExecutionStatus.FAILED), ("stable", ExecutionStatus.PASSED),
    ])
    for changed_status in (ExecutionStatus.SKIPPED, ExecutionStatus.ERROR):
        patched = _run_with_statuses([
            ("target", ExecutionStatus.PASSED), ("stable", changed_status),
        ])
        comparison = compare_runs(baseline, patched)
        assert "stable" in comparison.regressions
        assert orchestrator_status(comparison) is ValidationStatus.REGRESSION_DETECTED


def test_resolving_failure_cannot_hide_skipped_test_becoming_failed():
    baseline = _run_with_statuses([
        ("target", ExecutionStatus.FAILED), ("previously_skipped", ExecutionStatus.SKIPPED),
    ])
    patched = _run_with_statuses([
        ("target", ExecutionStatus.PASSED), ("previously_skipped", ExecutionStatus.FAILED),
    ])
    comparison = compare_runs(baseline, patched)
    assert comparison.resolved_failures == ["target"]
    assert comparison.regressions == ["previously_skipped"]
    assert orchestrator_status(comparison) is ValidationStatus.REGRESSION_DETECTED


def test_skipped_to_error_is_a_new_regression():
    comparison = compare_runs(
        _run_with_statuses([("case", ExecutionStatus.SKIPPED)]),
        _run_with_statuses([("case", ExecutionStatus.ERROR)]),
    )
    assert comparison.regressions == ["case"]
    assert orchestrator_status(comparison) is ValidationStatus.REGRESSION_DETECTED


def test_skipped_to_passed_is_not_a_resolved_failure_or_verified():
    comparison = compare_runs(
        _run_with_statuses([("case", ExecutionStatus.SKIPPED)]),
        _run_with_statuses([("case", ExecutionStatus.PASSED)]),
    )
    assert comparison.resolved_failures == []
    assert orchestrator_status(comparison) is ValidationStatus.UNCHANGED


def test_resolving_failure_cannot_hide_another_failure_becoming_skipped():
    baseline = _run_with_statuses([
        ("target", ExecutionStatus.FAILED), ("other_failure", ExecutionStatus.FAILED),
    ])
    patched = _run_with_statuses([
        ("target", ExecutionStatus.PASSED), ("other_failure", ExecutionStatus.SKIPPED),
    ])
    comparison = compare_runs(baseline, patched)
    assert comparison.resolved_failures == ["target"]
    assert comparison.regressions == ["other_failure"]
    assert orchestrator_status(comparison) is ValidationStatus.REGRESSION_DETECTED


def test_exhaustive_single_test_status_transitions_never_verify_lost_pass_or_unsupported_evidence():
    statuses = list(ExecutionStatus)
    for before in statuses:
        for after in statuses:
            comparison = compare_runs(_run_with_statuses([("case", before)]),
                                      _run_with_statuses([("case", after)]))
            result = orchestrator_status(comparison)
            if before is ExecutionStatus.PASSED and after is not ExecutionStatus.PASSED:
                assert result is not ValidationStatus.VERIFIED
                if comparison.status is ComparisonStatus.INDIVIDUAL:
                    assert comparison.regressions == ["case"]
            if comparison.status is ComparisonStatus.AGGREGATE_LIMITED:
                assert result is not ValidationStatus.VERIFIED


def test_unknown_run_or_test_status_is_incomplete():
    valid = _run_with_statuses([("case", ExecutionStatus.PASSED)])
    unknown_row = valid.model_copy(update={
        "test_results": [valid.test_results[0].model_copy(update={"status": "unknown"})],
    })
    unknown_run = valid.model_copy(update={"status": "unknown"})
    assert compare_runs(unknown_row, valid).status is ComparisonStatus.INCOMPLETE
    assert compare_runs(unknown_run, valid).status is ComparisonStatus.INCOMPLETE
    assert orchestrator_status(compare_runs(unknown_row, valid)) is ValidationStatus.INCONCLUSIVE


def test_missing_test_identifier_with_resolved_failure_is_aggregate_and_never_verified():
    baseline = _run_with_statuses([
        ("target", ExecutionStatus.FAILED), ("stable", ExecutionStatus.PASSED),
    ])
    patched = _run_with_statuses([("target", ExecutionStatus.PASSED)])
    comparison = compare_runs(baseline, patched)
    assert comparison.status is ComparisonStatus.AGGREGATE_LIMITED
    assert orchestrator_status(comparison) is ValidationStatus.INCONCLUSIVE


def test_public_report_maps_sensitive_identifiers_consistently_and_hides_raw_values(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    raw_ids = (
        "tests/test_service.py::test_login[api_key=secret-value]",
        "tests/test_service.py::test_payment[password=private-value]",
        "tests/test_service.py::test_path[/private/hidden/secret]",
    )
    config = config.model_copy(update={"test_ids": sorted(raw_ids[:2])})
    request = request.model_copy(update={"execution": config})
    baseline = _run_with_statuses([(test_id, ExecutionStatus.FAILED) for test_id in raw_ids])
    patched = _run_with_statuses([(test_id, ExecutionStatus.PASSED) for test_id in raw_ids])
    results = iter([baseline, patched])
    monkeypatch.setattr(orchestrator, "run_tests", lambda _: next(results))
    report = validate_behavior(request)
    serialized = report.model_dump_json()
    for raw_id in raw_ids:
        assert raw_id not in serialized
    reported_ids = [row.test_id for row in report.baseline_execution.test_results]
    assert reported_ids == [row.test_id for row in report.patched_execution.test_results]
    assert set(reported_ids) == set(report.resolved_failures)
    assert all(identifier.startswith("test-") for identifier in reported_ids)


def test_aggregate_improvement_to_zero_is_not_verified_or_mislabelled():
    baseline = _execution_result(ids=(), statuses=(), selected=0, summary_total=2, summary_failed=2,
                                 test_results=[], status=ExecutionStatus.FAILED)
    patched = _execution_result(ids=(), statuses=(), selected=0, summary_total=2, summary_failed=0,
                                test_results=[], status=ExecutionStatus.PASSED)
    comparison = compare_runs(baseline, patched)
    assert comparison.status is ComparisonStatus.AGGREGATE_LIMITED
    assert orchestrator_status(comparison) is ValidationStatus.INCONCLUSIVE


def test_lingering_process_or_cleanup_warning_cannot_be_verified():
    from intelligence.validation_engine.orchestrator import _status
    comparison = compare_runs(
        _execution_result().model_copy(update={"status": ExecutionStatus.INCOMPLETE,
                                               "process_group_cleanup_complete": False,
                                               "execution_warnings": ["child remains"]}),
        _execution_result(ids=("case",), statuses=(ExecutionStatus.PASSED,),
                          status=ExecutionStatus.PASSED),
    )
    assert comparison.status is ComparisonStatus.INCOMPLETE
    assert _status(comparison) is ValidationStatus.INCONCLUSIVE


def test_incomplete_comparison_cannot_produce_verified_report(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    results = iter([
        _execution_result(),
        _execution_result(ids=("case",), statuses=(ExecutionStatus.PASSED,), status=ExecutionStatus.INCOMPLETE,
                          output_capture_complete=False, process_group_cleanup_complete=False,
                          execution_warnings=["reader still alive"]),
    ])
    monkeypatch.setattr(orchestrator, "run_tests", lambda _: next(results))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.comparison_status is ComparisonStatus.INCOMPLETE


def orchestrator_status(comparison):
    from intelligence.validation_engine.orchestrator import _status
    return _status(comparison)


def test_public_report_omits_raw_output_and_scrubs_paths(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    def fake_run(execution):
        return _execution_result().model_copy(update={
            "stdout": f"api_key='example-secret' original={tmp_path} temp={execution.repository_root}",
        })
    monkeypatch.setattr(orchestrator, "run_tests", fake_run)
    report = validate_behavior(request)
    serialized = report.model_dump_json()
    assert "example-secret" not in serialized
    assert str(tmp_path) not in serialized
    assert report.baseline_execution.stdout == report.patched_execution.stdout == ""
    assert report.execution_output_policy == "omitted"


def test_public_report_opt_in_output_is_redacted_and_paths_scrubbed(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config,
                                include_raw_output=True)
    monkeypatch.setattr(orchestrator, "run_tests", lambda execution: _execution_result().model_copy(update={
        "stdout": f"api_key='example-secret' original={tmp_path} temp={execution.repository_root}",
    }))
    report = validate_behavior(request)
    serialized = report.model_dump_json()
    assert "example-secret" not in serialized
    assert str(tmp_path) not in serialized
    assert "[REDACTED" in serialized
    assert report.execution_output_policy == "redacted_opt_in"


class _ReaderFailureStream:
    def __init__(self, partial=False):
        self.partial = partial
        self.reads = 0

    def read(self, _size):
        self.reads += 1
        if self.partial and self.reads == 1:
            return b"partial bounded output"
        raise OSError("sensitive stream detail")


@pytest.mark.parametrize("failing_streams,partial", [
    (("stdout",), False), (("stderr",), False), (("stdout", "stderr"), False),
    (("stdout",), True),
])
def test_reader_exceptions_force_incomplete_execution_and_comparison(tmp_path, monkeypatch,
                                                                    failing_streams, partial):
    (tmp_path / "test_reader.py").write_text("def test_ok(): pass\n")
    request = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["test_reader.py"],
                                   framework=TestFramework.PYTEST)

    class FakeProcess:
        pid = 87654321
        returncode = 0
        def __init__(self, *_args, **_kwargs):
            self.stdout = (_ReaderFailureStream(partial) if "stdout" in failing_streams
                           else _ReaderFailureStream())
            self.stderr = (_ReaderFailureStream() if "stderr" in failing_streams
                           else _ReaderFailureStream())
            # Non-failing sides also terminate immediately with empty output.
            if "stdout" not in failing_streams:
                self.stdout = __import__("io").BytesIO(b"")
            if "stderr" not in failing_streams:
                self.stderr = __import__("io").BytesIO(b"")
        def wait(self, timeout=None):
            return self.returncode
        def poll(self):
            return self.returncode

    monkeypatch.setattr(execution_runner.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(execution_runner, "_group_exists", lambda _pid: False)
    result = run_tests(request)
    assert result.status is ExecutionStatus.INCOMPLETE
    assert result.output_capture_complete is False
    assert any("reader failed" in warning for warning in result.execution_warnings)
    assert "sensitive stream detail" not in " ".join(result.execution_warnings)
    comparison = compare_runs(_execution_result(), result)
    assert comparison.status is ComparisonStatus.INCOMPLETE
    assert orchestrator_status(comparison) is not ValidationStatus.VERIFIED


@pytest.mark.skipif(os.name != "posix", reason="process-group cleanup test requires POSIX")
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_runner_marks_child_retaining_output_pipe_incomplete(tmp_path, stream):
    (tmp_path / "test_child.py").write_text(
        "import subprocess, sys\n"
        "def test_child():\n"
        f"    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout={'subprocess.DEVNULL' if stream == 'stderr' else 'None'}, stderr={'None' if stream == 'stderr' else 'subprocess.DEVNULL'})\n"
    )
    request = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["test_child.py"],
                                   framework=TestFramework.PYTEST, timeout_seconds=5)
    result = run_tests(request)
    assert result.status is ExecutionStatus.INCOMPLETE
    assert result.execution_warnings


def test_runner_marks_timeout_and_cleans_process_group(tmp_path):
    (tmp_path / "test_slow.py").write_text(
        "import subprocess, sys, time\n"
        "def test_slow():\n"
        "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    time.sleep(5)\n"
    )
    request = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["test_slow.py"],
                                   framework=TestFramework.PYTEST, timeout_seconds=0.2)
    result = run_tests(request)
    assert result.status is ExecutionStatus.TIMEOUT
    assert result.process_group_cleanup_complete


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
@pytest.mark.parametrize("kind", ["acl", "xattr"])
def test_validate_behavior_rejects_source_metadata_with_accurate_report(tmp_path, kind):
    from intelligence.validation_engine.orchestrator import METADATA_LIMITATION
    _, _, _, _, repair = make_context(tmp_path)
    target = tmp_path / "app" / "service.py"
    if kind == "acl":
        _add_test_acl(target)
    else:
        _set_test_xattr(target)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert report.patch_status.value == "not_attempted"
    assert METADATA_LIMITATION in report.limitations
    assert EXCLUSION_POLICY in report.limitations
    assert any("ACL or extended-attribute" in warning for warning in report.warnings)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS ACL inheritance check is darwin-only")
def test_macos_non_inheritable_ancestor_acl_is_allowed_while_inheritable_is_rejected(tmp_path):
    import intelligence.validation_engine.workspace as workspace
    parent = tmp_path / "ancestor"
    base = parent / "base"
    base.mkdir(parents=True)
    subprocess.run(["/bin/chmod", "+a", "everyone deny delete", str(parent)], check=True, capture_output=True)
    try:
        descriptor = workspace.open_trusted_directory_fd(base.resolve())
        os.close(descriptor)

        repo = tmp_path / "repo"
        repo.mkdir()
        _, _, _, _, repair = make_context(repo)
        request = ValidationRequest(
            repository_root=str(repo), patch=make_patch(repair), repair_request=repair,
            temporary_base_directory=str(base),
        )
        report = validate_behavior(request)
        assert report.status is ValidationStatus.INCONCLUSIVE
        assert report.patch_status.value == "applied"
        assert report.workspace_status is WorkspaceStatus.CLEANED
    finally:
        subprocess.run(["/bin/chmod", "-N", str(parent)], check=False, capture_output=True)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="metadata inspection supports macOS/Linux")
@pytest.mark.parametrize("kind", ["inheritable_acl", "xattr"])
def test_validate_behavior_rejects_temporary_base_ancestor_metadata(tmp_path, kind):
    parent = tmp_path / "temp-ancestor"
    base = parent / "base"
    base.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _, _, _, _, repair = make_context(repo)
    if kind == "inheritable_acl":
        _add_inheritable_test_acl(parent)
    else:
        _set_test_xattr(parent)
    request = ValidationRequest(
        repository_root=str(repo), patch=make_patch(repair), repair_request=repair,
        temporary_base_directory=str(base),
    )
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.workspace_status is WorkspaceStatus.NOT_CREATED
    assert any("ACL or extended-attribute" in warning for warning in report.warnings)


def test_com_apple_macl_is_rejected_on_repo_and_ancestor(tmp_path, monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    monkeypatch.setattr(workspace, "_metadata_functions",
                        lambda: (object(), None, None, None, None, None))
    monkeypatch.setattr(workspace, "_list_xattr_names", lambda _fd, _fn: {b"com.apple.macl"})
    with pytest.raises(WorkspaceMetadataError, match="extended attributes"):
        workspace.assert_no_unsupported_metadata(0, inheritance_check=False)
    with pytest.raises(WorkspaceMetadataError, match="ancestor"):
        workspace.assert_no_unsupported_metadata(0, inheritance_check=True)


def test_metadata_error_during_patch_application_is_inconclusive_with_metadata_warning(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair)

    def fail_metadata(*_args, **_kwargs):
        try:
            raise WorkspaceMetadataError("injected patch metadata failure")
        except WorkspaceMetadataError as error:
            raise PatchApplicationError("metadata failed") from error

    monkeypatch.setattr(orchestrator, "apply_patch", fail_metadata)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "failed"
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert any("ACL or extended-attribute" in warning for warning in report.warnings)


def test_metadata_error_during_pre_execution_recheck_and_runtime_setup(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    real_manifest = orchestrator.build_tree_manifest
    calls = 0
    ran = []

    def fail_on_recheck(source, limits, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 6:
            raise WorkspaceMetadataError("injected post-patch metadata error")
        return real_manifest(source, limits, **kwargs)

    monkeypatch.setattr(orchestrator, "build_tree_manifest", fail_on_recheck)
    monkeypatch.setattr(orchestrator, "run_tests", lambda _cfg: ran.append(True))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.patch_status.value == "applied"
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert not ran
    assert any("ACL or extended-attribute" in warning for warning in report.warnings)

    monkeypatch.setattr(orchestrator, "build_tree_manifest", real_manifest)
    real_assert = orchestrator.assert_no_unsupported_metadata
    runtime_checks = 0
    # Runtime directories are created descriptor-relatively, so the trigger is the
    # runtime directory creation itself rather than an open of its path.
    runtime_state = {"created": False}

    def fail_runtime_metadata(fd):
        nonlocal runtime_checks
        if runtime_state["created"]:
            runtime_checks += 1
            raise WorkspaceMetadataError("runtime xattr")
        return real_assert(fd)

    real_create = orchestrator.create_directory_at

    def track_runtime_create(parent_fd, prefix):
        name, descriptor = real_create(parent_fd, prefix)
        if prefix.startswith(".nexcode-runtime-"):
            runtime_state["created"] = True
        return name, descriptor

    monkeypatch.setattr(orchestrator, "create_directory_at", track_runtime_create)
    monkeypatch.setattr(orchestrator, "assert_no_unsupported_metadata", fail_runtime_metadata)
    runtime_report = validate_behavior(request)
    assert runtime_checks >= 1
    assert runtime_report.status is ValidationStatus.INCONCLUSIVE
    assert runtime_report.comparison_status is ComparisonStatus.INCOMPLETE
    assert runtime_report.baseline_execution.status is ExecutionStatus.INCOMPLETE
    assert any("ACL or extended-attribute" in warning for warning in runtime_report.warnings)


@pytest.mark.parametrize("stage", ["before_patch", "after_patch"])
def test_baseline_manifest_change_around_patching_prevents_verified(tmp_path, monkeypatch, stage):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    real_apply = orchestrator.apply_patch
    ran = []

    def mutate_baseline(patch, patched_copy, original_hashes):
        baseline_copy = next(patched_copy.parent.glob("baseline-*"))
        target = baseline_copy / "app" / "service.py"
        if stage == "before_patch":
            raise AssertionError("apply_patch should not run when baseline changed beforehand")
        real_apply(patch, patched_copy, original_hashes)
        target.write_text("def calculate(value):\n    return value + 99\n")

    if stage == "before_patch":
        real_manifest = orchestrator.build_tree_manifest
        seen = 0

        def mutate_before_patch(source, limits, **kwargs):
            nonlocal seen
            seen += 1
            if seen == 5:
                (source / "app" / "service.py").write_text("def calculate(value):\n    return value + 99\n")
            return real_manifest(source, limits, **kwargs)

        monkeypatch.setattr(orchestrator, "build_tree_manifest", mutate_before_patch)
    monkeypatch.setattr(orchestrator, "apply_patch", mutate_baseline)
    monkeypatch.setattr(orchestrator, "run_tests", lambda _cfg: ran.append(True))
    report = validate_behavior(request)
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert not ran
    if stage == "before_patch":
        assert report.patch_status.value == "not_attempted"
        assert any("before patch application" in warning for warning in report.warnings)
    else:
        assert report.patch_status.value == "applied"
        assert any("after patch application" in warning for warning in report.warnings)


def test_first_party_files_in_build_dist_node_modules_and_env_are_preserved_and_verified(tmp_path, monkeypatch):
    import hashlib
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    first_party = {
        "build/helpers.py": "def helper():\n    return 2\n",
        "dist/data.txt": "asset-v1\n",
        "node_modules/local_pkg/mod.py": "VALUE = 3\n",
        "env/settings.py": "MODE = 'prod'\n",
    }
    for rel, content in first_party.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    # Also patch build/helpers.py via a RepairPlan targeting build/helpers.py directly.
    plan = repair.plan.model_copy(update={
        "affected_files": ["build/helpers.py"],
        "affected_locations": [repair.plan.affected_locations[0].model_copy(update={"file_path": "build/helpers.py"})],
        "actions": [repair.plan.actions[0].model_copy(update={
            "file_path": "build/helpers.py",
            "locations": [repair.plan.actions[0].locations[0].model_copy(update={"file_path": "build/helpers.py"})],
        })],
    })
    # Recompute deterministic request/plan IDs? validate_patch only checks plan_id/diagnosis_id match and fingerprint.
    build_repair = repair.model_copy(update={"plan": plan, "allowed_files": ["build/helpers.py"]})
    digest = hashlib.sha256(first_party["build/helpers.py"].encode("utf-8")).hexdigest()
    patch = make_patch(build_repair, expected_text="    return 2\n", replacement="    return 4\n")
    patch = patch.model_copy(update={"files": [patch.files[0].model_copy(update={
        "file_path": "build/helpers.py", "expected_original_sha256": digest,
    })]})
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    request = ValidationRequest(repository_root=str(tmp_path), patch=patch, repair_request=build_repair,
                                execute_tests=True, execution_authorized=True, execution=config)
    seen_contents = []

    def inspect_and_run(cfg):
        ws = Path(cfg.repository_root)
        for rel in first_party:
            assert (ws / rel).exists()
        seen_contents.append((ws / "build/helpers.py").read_text())
        failed_or_passed = ExecutionStatus.FAILED if len(seen_contents) == 1 else ExecutionStatus.PASSED
        return _execution_result(ids=("tests/test_service.py::test_calculate",),
                                 statuses=(failed_or_passed,))

    monkeypatch.setattr(orchestrator, "run_tests", inspect_and_run)
    report = validate_behavior(request)
    assert report.status is ValidationStatus.VERIFIED
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert "return 2" in seen_contents[0]
    assert "return 4" in seen_contents[1]
    assert EXCLUSION_POLICY in report.limitations


def test_exclusion_policy_exposed_across_all_report_outcomes(tmp_path, monkeypatch):
    import intelligence.validation_engine.orchestrator as orchestrator
    _, _, _, _, repair = make_context(tmp_path)
    config = TestExecutionRequest(repository_root=str(tmp_path), test_paths=["tests/test_service.py"],
                                  framework=TestFramework.PYTEST)
    # 1. BLOCKED (unauthorized)
    blocked = validate_behavior(ValidationRequest(
        repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
        execute_tests=True, execution_authorized=False,
    ))
    assert blocked.status is ValidationStatus.BLOCKED
    assert EXCLUSION_POLICY in blocked.limitations

    # 2. INCONCLUSIVE (skipped execution)
    inconclusive = validate_behavior(ValidationRequest(
        repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
    ))
    assert inconclusive.status is ValidationStatus.INCONCLUSIVE
    assert EXCLUSION_POLICY in inconclusive.limitations

    # 3. VERIFIED / REGRESSION_DETECTED / UNCHANGED
    for pair, expected_status in (
        ((ExecutionStatus.FAILED, ExecutionStatus.PASSED), ValidationStatus.VERIFIED),
        ((ExecutionStatus.PASSED, ExecutionStatus.FAILED), ValidationStatus.REGRESSION_DETECTED),
        ((ExecutionStatus.PASSED, ExecutionStatus.PASSED), ValidationStatus.UNCHANGED),
    ):
        seq = iter(pair)
        monkeypatch.setattr(orchestrator, "run_tests",
                            lambda _cfg, s=seq: _execution_result(ids=("c",), statuses=(next(s),)))
        rep = validate_behavior(ValidationRequest(
            repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
            execute_tests=True, execution_authorized=True, execution=config,
        ))
        assert rep.status is expected_status
        assert EXCLUSION_POLICY in rep.limitations

    # 4. FAILED (infrastructure failure)
    monkeypatch.setattr(orchestrator, "validate_patch", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")))
    failed = validate_behavior(ValidationRequest(
        repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
    ))
    assert failed.status is ValidationStatus.FAILED
    assert EXCLUSION_POLICY in failed.limitations


def test_linux_posix_acl_and_security_capability_inspection_logic(monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    monkeypatch.setattr(sys, "platform", "linux")
    for attr in (b"system.posix_acl_access", b"system.posix_acl_default", b"security.capability"):
        monkeypatch.setattr(os, "listxattr", lambda _fd, a=attr: [a.decode()], raising=False)
        with pytest.raises(WorkspaceMetadataError, match="extended attributes"):
            workspace.assert_no_unsupported_metadata(0, inheritance_check=False)
        with pytest.raises(WorkspaceMetadataError, match="ancestor"):
            workspace.assert_no_unsupported_metadata(0, inheritance_check=True)

    def fail_enotsup(_fd):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "listxattr", fail_enotsup, raising=False)
    with pytest.raises(WorkspaceMetadataError, match="could not be inspected"):
        workspace.assert_no_unsupported_metadata(0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux ACL/capability kernel checks require Linux")
def test_linux_validate_behavior_rejects_posix_acl_and_capability(tmp_path):
    _, _, _, _, repair = make_context(tmp_path)
    target = tmp_path / "app" / "service.py"
    _add_test_acl(target)
    report = validate_behavior(ValidationRequest(
        repository_root=str(tmp_path), patch=make_patch(repair), repair_request=repair,
    ))
    assert report.status is ValidationStatus.INCONCLUSIVE
    assert report.workspace_status is WorkspaceStatus.CLEANED
    assert any("ACL or extended-attribute" in warning for warning in report.warnings)


def test_metadata_inspection_error_paths_fail_closed(monkeypatch):
    import intelligence.validation_engine.workspace as workspace
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(WorkspaceMetadataError, match="unsupported"):
        workspace._metadata_functions()

    monkeypatch.setattr(sys, "platform", "darwin")
    def bad_acl(_fd, _kind):
        ctypes.set_errno(errno.EOPNOTSUPP)
        return None
    monkeypatch.setattr(workspace, "_metadata_functions",
                        lambda: (lambda *_a: 0, bad_acl, lambda _p: 0, None, None, None))
    with pytest.raises(WorkspaceMetadataError, match="ACL presence"):
        workspace.assert_no_unsupported_metadata(0)

    def ok_acl(_fd, _kind):
        ctypes.set_errno(errno.ENOENT)
        return None
    def oversized_xattr(_fd, _buf, _size, _opts):
        return 2_000_000
    monkeypatch.setattr(workspace, "_metadata_functions",
                        lambda: (oversized_xattr, ok_acl, lambda _p: 0, None, None, None))
    with pytest.raises(WorkspaceMetadataError, match="inspection limit"):
        workspace.assert_no_unsupported_metadata(0)

    def erange_xattr(_fd, buf, _size, _opts):
        if buf is None:
            return 8
        ctypes.set_errno(errno.ERANGE)
        return -1
    monkeypatch.setattr(workspace, "_metadata_functions",
                        lambda: (erange_xattr, ok_acl, lambda _p: 0, None, None, None))
    with pytest.raises(WorkspaceMetadataError, match="changed during inspection"):
        workspace.assert_no_unsupported_metadata(0)
