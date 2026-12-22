
"""Mocked lifecycle tests for DockerManager."""

import io
import subprocess

import pytest

from intelligence.execution_engine.models import ExecutionStatus, TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from sandbox.docker_manager import DockerManager


IMAGE_ID = "sha256:" + ("a" * 64)
CONTAINER_ID = "b" * 64


@pytest.fixture
def repository(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()

    (tests / "test_sample.py").write_text(
        "def test_example():\n    assert True\n"
    )

    return tmp_path


def make_request(repository):
    return TestExecutionRequest(
        repository_root=str(repository),
        test_paths=["tests"],
        framework=TestFramework.PYTEST,
    )


class FakeProcess:
    def __init__(self, stdout="", stderr="", exit_code=0):
        self.stdout = io.BytesIO(stdout.encode())
        self.stderr = io.BytesIO(stderr.encode())
        self.returncode = exit_code
        self.pid = 1_000_000_000

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


def configure_docker_mocks(
    monkeypatch,
    *,
    stdout="tests/test_sample.py::test_example PASSED\n1 passed in 0.01s\n",
    stderr="",
    create_code=0,
    remove_code=0,
    exit_code=0,
):
    calls = []
    from sandbox import docker_manager
    monkeypatch.setattr(docker_manager, "_read_docker_report", lambda *args: None)

    def fake_run(argv, **kwargs):
        calls.append(argv)

        if argv[1] == "create":
            return subprocess.CompletedProcess(
                argv,
                create_code,
                stdout=CONTAINER_ID if create_code == 0 else "",
                stderr="create failed" if create_code else "",
            )

        if argv[1] == "rm":
            return subprocess.CompletedProcess(
                argv,
                remove_code,
                stdout="removed" if remove_code == 0 else "",
                stderr="remove failed" if remove_code else "",
            )

        raise AssertionError(f"Unexpected Docker command: {argv}")

    def fake_popen(argv, **kwargs):
        assert argv[1:3] == ["start", "--attach"]
        return FakeProcess(stdout, stderr, exit_code)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    return calls


def make_manager():
    return DockerManager(
        docker_binary="/usr/bin/docker",
        image_id=IMAGE_ID,
    )


def test_successful_execution_removes_container(
    monkeypatch,
    repository,
):
    calls = configure_docker_mocks(monkeypatch)

    result = make_manager().run_tests(
        make_request(repository),
        workspace_root=repository,
    )

    assert result.status is ExecutionStatus.PASSED
    assert result.summary.passed == 1
    assert result.output_capture_complete
    assert result.process_group_cleanup_complete
    assert result.execution_warnings == []

    assert calls[0][1] == "create"
    assert calls[1][1:3] == ["rm", "--force"]


def test_failed_container_removal_marks_execution_incomplete(
    monkeypatch,
    repository,
):
    configure_docker_mocks(
        monkeypatch,
        remove_code=1,
    )

    result = make_manager().run_tests(
        make_request(repository),
        workspace_root=repository,
    )

    assert result.status is ExecutionStatus.INCOMPLETE
    assert not result.process_group_cleanup_complete
    assert any(
        "removal" in warning.lower()
        for warning in result.execution_warnings
    )


def test_docker_creation_failure_raises_launch_error(
    monkeypatch,
    repository,
):
    from intelligence.execution_engine.command import ProcessLaunchError

    configure_docker_mocks(
        monkeypatch,
        create_code=1,
    )

    with pytest.raises(ProcessLaunchError):
        make_manager().run_tests(
            make_request(repository),
            workspace_root=repository,
        )


def test_failed_tests_are_not_reported_as_passed(
    monkeypatch,
    repository,
):
    configure_docker_mocks(
        monkeypatch,
        stdout=(
            "tests/test_sample.py::test_example FAILED\n"
            "1 failed in 0.01s\n"
        ),
        exit_code=1,
    )

    result = make_manager().run_tests(
        make_request(repository),
        workspace_root=repository,
    )

    assert result.status is ExecutionStatus.FAILED
    assert result.summary.failed == 1


def _structured_report(*, status="passed", collection_error=False, exit_status=0):
    import json

    return json.dumps({
        "version": 1,
        "tests": [{
            "test_id": "tests/test_sample.py::test_example",
            "status": status,
            "duration_seconds": 0.02,
            "expected": False,
            "unexpected_pass": False,
            "failure_message": "AssertionError" if status == "failed" else None,
        }],
        "collection_error": collection_error,
        "internal_error": False,
        "deselected_count": 0,
        "exit_status": exit_status,
    }).encode()


def test_structured_report_is_used_and_retrieved_before_removal(monkeypatch, repository):
    calls = configure_docker_mocks(monkeypatch)
    from sandbox import docker_manager
    original_remove = DockerManager._remove_container
    seen = []

    def read_report(binary, container, path):
        seen.append((path, len(calls)))
        return _structured_report()

    monkeypatch.setattr(docker_manager, "_read_docker_report", read_report)
    def remove(self, ref):
        seen.append(("removed", len(calls)))
        return original_remove(self, ref)
    monkeypatch.setattr(DockerManager, "_remove_container", remove)
    result = make_manager().run_tests(make_request(repository), workspace_root=repository)

    assert result.status is ExecutionStatus.PASSED
    assert result.test_results[0].duration_seconds == 0.02
    assert seen[0][0].startswith("/tmp/nexcode-report-")
    assert seen[0][0] != "removed"
    assert seen[1][0] == "removed"
    env = next(arg for arg in calls[0] if arg.startswith("NEXCODE_PYTEST_REPORT="))
    assert env.split("=", 1)[1] == seen[0][0]


@pytest.mark.parametrize("report", [None, b"not-json"])
def test_missing_or_malformed_report_falls_back(monkeypatch, repository, report):
    configure_docker_mocks(monkeypatch)
    from sandbox import docker_manager
    monkeypatch.setattr(docker_manager, "_read_docker_report", lambda *args: report)

    result = make_manager().run_tests(make_request(repository), workspace_root=repository)

    assert result.status is ExecutionStatus.PASSED
    assert result.test_results[0].test_id.endswith("test_example")


def test_structured_collection_error_is_execution_error(monkeypatch, repository):
    configure_docker_mocks(monkeypatch, exit_code=2)
    from sandbox import docker_manager
    monkeypatch.setattr(docker_manager, "_read_docker_report", lambda *args: _structured_report(collection_error=True, exit_status=2))

    result = make_manager().run_tests(make_request(repository), workspace_root=repository)

    assert result.status is ExecutionStatus.ERROR
    assert result.summary.total == 1


def test_structured_failed_test_cannot_be_marked_passed(monkeypatch, repository):
    configure_docker_mocks(monkeypatch, exit_code=1)
    from sandbox import docker_manager
    monkeypatch.setattr(docker_manager, "_read_docker_report", lambda *args: _structured_report(status="failed", exit_status=1))

    result = make_manager().run_tests(make_request(repository), workspace_root=repository)

    assert result.status is ExecutionStatus.FAILED
    assert result.summary.failed == 1


def test_stdout_is_bounded(
    monkeypatch,
    repository,
):
    configure_docker_mocks(
        monkeypatch,
        stdout="X" * 100_000,
    )

    from sandbox import ResourceLimits

    manager = DockerManager(
        docker_binary="/usr/bin/docker",
        image_id=IMAGE_ID,
        limits=ResourceLimits(max_stdout_bytes=1024),
    )

    result = manager.run_tests(
        make_request(repository),
        workspace_root=repository,
    )

    assert len(result.stdout.encode()) <= 1024
    assert result.stdout_truncated
    assert not result.output_capture_complete
    assert result.status is ExecutionStatus.INCOMPLETE
