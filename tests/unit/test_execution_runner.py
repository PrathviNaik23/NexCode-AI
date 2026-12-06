
import io
from subprocess import TimeoutExpired
from unittest.mock import patch

import pytest

from intelligence.execution_engine import (
    ExecutionError,
    ExecutionStatus,
    TestExecutionRequest,
    run_tests,
)
from intelligence.execution_engine import runner
from intelligence.test_engine.models import TestFramework


def request(root, timeout=2):
    (root / "test_x.py").write_text("def test_ok(): pass\n")
    return TestExecutionRequest(
        repository_root=str(root),
        test_paths=["test_x.py"],
        framework=TestFramework.PYTEST,
        timeout_seconds=timeout,
    )


class FakeProcess:
    pid = 1234

    def __init__(self, *args, **kwargs):
        self.stdout = io.BytesIO(b"sample stdout")
        self.stderr = io.BytesIO(b"sample stderr")
        self.returncode = 0
        self.timeout = False

    def wait(self, timeout=None):
        if self.timeout and timeout is not None:
            raise TimeoutExpired("cmd", timeout)
        return self.returncode

    def poll(self):
        return self.returncode


def test_runner_captures_output(tmp_path):
    with patch.object(runner.subprocess, "Popen", FakeProcess):
        result = run_tests(request(tmp_path))

    assert result.stdout == "sample stdout"
    assert result.stderr == "sample stderr"
    assert result.status is ExecutionStatus.PASSED


def test_timeout_and_launch_error(tmp_path):
    class TimeoutProcess(FakeProcess):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.timeout = True
            self.returncode = -9

    with (
        patch.object(runner.subprocess, "Popen", TimeoutProcess),
        patch.object(runner, "_terminate"),
    ):
        result = run_tests(request(tmp_path))

    assert result.timed_out
    assert result.status is ExecutionStatus.TIMEOUT

    with patch.object(
        runner.subprocess,
        "Popen",
        side_effect=OSError("missing"),
    ):
        with pytest.raises(ExecutionError):
            run_tests(request(tmp_path))


def test_invalid_selector_is_rejected_before_process_creation(tmp_path):
    req = request(tmp_path).model_copy(
        update={"test_ids": ["../outside.py::test_run"]}
    )

    with patch.object(runner.subprocess, "Popen") as popen:
        with pytest.raises(ExecutionError):
            run_tests(req)

    popen.assert_not_called()


def test_macos_sandbox_profile_uses_default_deny(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.sys, "platform", "darwin")

    profile = runner._macos_sandbox_profile(str(tmp_path))

    assert "(deny default)" in profile
    assert "(allow process*)" in profile
    assert "(allow file-read*)" in profile


def test_macos_sandbox_profile_denies_git_writes_after_workspace_grant(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(runner.sys, "platform", "darwin")

    profile = runner._macos_sandbox_profile(str(tmp_path))

    workspace_write = profile.index(
        f"(allow file-write* (subpath {runner.json.dumps(str(tmp_path))}))"
    )
    git_write_deny = profile.index(
        f"(deny file-write* (subpath "
        f"{runner.json.dumps(str(tmp_path / '.git'))}))"
    )

    assert workspace_write < git_write_deny


def test_macos_sandbox_profile_does_not_grant_network_access(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(runner.sys, "platform", "darwin")

    profile = runner._macos_sandbox_profile(str(tmp_path))

    assert "(deny default)" in profile
    assert "(allow network" not in profile
    assert "(allow network-outbound" not in profile


def test_macos_sandbox_profile_rejects_non_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.sys, "platform", "linux")

    with pytest.raises(ExecutionError):
        runner._macos_sandbox_profile(str(tmp_path))


def test_macos_sandbox_fails_closed_when_sandbox_exec_is_missing(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(runner.sys, "platform", "darwin")
    monkeypatch.setattr(runner.os.path, "isfile", lambda _path: False)

    req = request(tmp_path)

    with pytest.raises(ExecutionError):
        runner._macos_sandbox_argv(req, ["python", "-m", "pytest"])
