"""Genuine subprocess tests for the descriptor-bound launcher (Milestone 16 P0).

These tests execute real processes against real directories. Nothing about the
launch path is mocked: the point is to show that a workspace path replaced after
verification cannot redirect execution, that a descriptor identity mismatch is
reported as INCOMPLETE instead of a test outcome, and that the post-run manifest
describes the tree that executed rather than whatever now occupies its path.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from intelligence.execution_engine import ExecutionStatus, TestExecutionRequest, run_tests
from intelligence.execution_engine.launcher import LAUNCHER_EXIT_REFUSED
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import WorkspaceLimits
from intelligence.validation_engine.orchestrator import _post_run_manifest
from intelligence.validation_engine.workspace import (
    WorkspaceError, build_tree_manifest, entries_differ,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-bound launching is POSIX-only")

MARKER_TEST = (
    "import os, pathlib\n"
    "\n"
    "\n"
    "def test_marker():\n"
    "    pathlib.Path('{marker}').write_text(os.getcwd())\n"
)


def _open_directory(path: Path) -> int:
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY)


def _request(root: Path, *, paths=("test_marker.py",), working_directory=None) -> TestExecutionRequest:
    return TestExecutionRequest(
        repository_root=str(root), test_paths=list(paths),
        framework=TestFramework.PYTEST, working_directory=working_directory,
    )


def _bound(request: TestExecutionRequest, descriptor: int, identity=None) -> TestExecutionRequest:
    identity = identity if identity is not None else _identity(descriptor)
    return request.model_copy(update={
        "launch_directory_fd": descriptor, "launch_directory_identity": identity,
    })


def _identity(descriptor: int) -> tuple[int, int]:
    info = os.fstat(descriptor)
    return info.st_dev, info.st_ino


def test_path_replaced_before_launch_executes_the_pinned_directory(tmp_path):
    """The exact window after verification and before launch, made deterministic.

    The pinned descriptor was verified first, then the workspace path was
    renamed away and an attacker tree was moved into its place. The launcher
    enters the descriptor, so the attacker code must never run.
    """
    victim = tmp_path / "workspace"
    victim.mkdir()
    (victim / "test_marker.py").write_text(MARKER_TEST.format(marker="victim-executed.txt"))
    attacker = tmp_path / "attacker"
    attacker.mkdir()
    (attacker / "test_marker.py").write_text(MARKER_TEST.format(marker="attacker-executed.txt"))

    pinned = _open_directory(victim)
    try:
        identity = _identity(pinned)
        moved = tmp_path / "workspace-moved"
        os.rename(victim, moved)
        os.rename(attacker, victim)
        assert (victim / "test_marker.py").read_text() == MARKER_TEST.format(marker="attacker-executed.txt")

        result = run_tests(_bound(_request(victim), pinned, identity))
    finally:
        os.close(pinned)

    assert result.status is ExecutionStatus.PASSED, result.stderr
    assert (moved / "victim-executed.txt").exists(), "the verified directory must be the working directory"
    assert not (victim / "attacker-executed.txt").exists(), "the attacker tree must never be executed"
    assert not (moved / "attacker-executed.txt").exists()
    assert Path((moved / "victim-executed.txt").read_text()).resolve() == moved.resolve()


def test_launcher_identity_mismatch_is_reported_incomplete(tmp_path):
    """A descriptor that no longer matches the recorded identity must not execute."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "test_marker.py").write_text(MARKER_TEST.format(marker="wrong-identity.txt"))

    pinned = _open_directory(workspace)
    try:
        identity = _identity(pinned)
        stale = (identity[0], identity[1] + 1_000_000)
        result = run_tests(_bound(_request(workspace), pinned, stale))
    finally:
        os.close(pinned)

    assert result.status is ExecutionStatus.INCOMPLETE
    assert result.exit_code == LAUNCHER_EXIT_REFUSED
    assert any("launcher refused" in warning for warning in result.execution_warnings)
    assert "identity" in result.stderr
    assert not (workspace / "wrong-identity.txt").exists(), "no test process may run after a refusal"


def test_child_working_directory_is_the_pinned_directory(tmp_path):
    """The working directory comes from the descriptor, including a nested one."""
    real = tmp_path / "real"
    (real / "pkg").mkdir(parents=True)
    (real / "pkg" / "test_marker.py").write_text(MARKER_TEST.format(marker="cwd.txt"))
    decoy = tmp_path / "decoy"
    (decoy / "pkg").mkdir(parents=True)
    (decoy / "test_marker.py").write_text(MARKER_TEST.format(marker="decoy.txt"))
    (decoy / "pkg" / "test_marker.py").write_text(MARKER_TEST.format(marker="decoy.txt"))

    pinned = _open_directory(real)
    try:
        identity = _identity(pinned)
        request = _request(decoy, working_directory="pkg")
        result = run_tests(_bound(request, pinned, identity))
    finally:
        os.close(pinned)

    assert result.status is ExecutionStatus.PASSED, result.stderr
    assert (real / "pkg" / "cwd.txt").exists()
    assert not (decoy / "decoy.txt").exists()
    assert Path((real / "pkg" / "cwd.txt").read_text()).resolve() == (real / "pkg").resolve()


def test_post_run_manifest_detects_path_replacement_during_execution(tmp_path):
    """A run that moves its own workspace away is detected by the pinned descriptor.

    The test process replaces the path its workspace occupied while it runs. The
    post-run manifest is derived from the descriptor that was verified, and the
    path is only used to confirm it still names that object.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "module.py").write_text("VALUE = 1\n")
    (workspace / "test_swap.py").write_text(
        "import os, pathlib\n"
        "\n"
        "\n"
        "def test_swap():\n"
        "    cwd = os.getcwd()\n"
        "    os.rename(cwd, cwd + '-moved')\n"
        "    os.mkdir(cwd)\n"
        "    pathlib.Path(os.path.join(cwd, 'module.py')).write_text('VALUE = 2\\n')\n"
    )
    before = build_tree_manifest(workspace, WorkspaceLimits())

    pinned = _open_directory(workspace)
    try:
        identity = _identity(pinned)
        result = run_tests(_bound(_request(workspace, paths=("test_swap.py",)), pinned, identity))
        moved = Path(str(workspace) + "-moved")
        assert moved.exists(), f"the test process must have run: {result.stderr}"
        assert (workspace / "module.py").read_text() == "VALUE = 2\n"

        # The descriptor still describes the tree that executed; the path does not.
        assert not entries_differ(before, build_tree_manifest(workspace, WorkspaceLimits(), source_fd=pinned))
        assert entries_differ(before, build_tree_manifest(workspace, WorkspaceLimits()))
        with pytest.raises((WorkspaceError, OSError)):
            _post_run_manifest(workspace, pinned, WorkspaceLimits(), frozenset())
    finally:
        os.close(pinned)


def test_execution_writes_no_bytecode_into_the_workspace(tmp_path):
    """PYTHONDONTWRITEBYTECODE=1 keeps the executed tree free of new .pyc files."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "module.py").write_text("VALUE = 1\n")
    (workspace / "test_marker.py").write_text(
        "import module\n"
        "\n"
        "\n"
        "def test_import():\n"
        "    assert module.VALUE == 1\n"
    )

    pinned = _open_directory(workspace)
    try:
        result = run_tests(_bound(_request(workspace), pinned))
    finally:
        os.close(pinned)

    assert result.status is ExecutionStatus.PASSED, result.stderr
    assert not [path for path in workspace.rglob("__pycache__")], "no bytecode cache may be created"
    assert not [path for path in workspace.rglob("*.pyc")]
