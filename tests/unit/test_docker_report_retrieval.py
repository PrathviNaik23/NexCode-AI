import io
import subprocess
import tarfile
from unittest.mock import patch

from sandbox.docker_manager import _read_docker_report


REPORT_PATH = "/tmp/nexcode-report-" + ("a" * 32) + ".json"
REPORT_NAME = "nexcode-report-" + ("a" * 32) + ".json"


def make_tar(filename: str, data: bytes) -> bytes:
    buffer = io.BytesIO()

    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    return buffer.getvalue()


class FakeProcess:
    """Small Popen stand-in with the lifecycle used by report retrieval."""

    def __init__(self, stdout: bytes = b"", returncode: int = 0) -> None:
        self.stdout = io.BytesIO(stdout)
        self.returncode = returncode
        self.killed = False
        self.wait_calls = 0

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def read_with_process(process: FakeProcess) -> bytes | None:
    with patch(
        "sandbox.docker_manager.subprocess.Popen",
        return_value=process,
    ) as mocked_popen:
        result = _read_docker_report(
            "/usr/bin/docker",
            "nexcode-test-container",
            REPORT_PATH,
        )

    mocked_popen.assert_called_once()
    return result


def test_reads_valid_docker_report():
    expected = b'{"version":1,"tests":[]}'
    process = FakeProcess(make_tar(REPORT_NAME, expected))

    actual = read_with_process(process)

    assert actual == expected
    assert not process.killed


def test_rejects_unexpected_archive_filename():
    process = FakeProcess(make_tar("unexpected.json", b'{"version":1}'))

    assert read_with_process(process) is None
    assert not process.killed


def test_rejects_oversized_report():
    oversized = b"x" * 1_000_001
    process = FakeProcess(make_tar(REPORT_NAME, oversized))

    assert read_with_process(process) is None
    assert not process.killed


def test_kills_docker_copy_when_archive_exceeds_output_limit():
    oversized_archive = b"x" * (1_000_000 + 65_537)
    process = FakeProcess(oversized_archive)

    assert read_with_process(process) is None
    assert process.killed


def test_returns_none_when_docker_copy_fails():
    process = FakeProcess(returncode=1)

    assert read_with_process(process) is None


def test_returns_none_when_docker_copy_times_out():
    class TimedOutProcess(FakeProcess):
        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired(
                    cmd=["/usr/bin/docker", "cp"],
                    timeout=timeout,
                )
            return self.returncode

    process = TimedOutProcess()

    assert read_with_process(process) is None
    assert process.killed
    assert process.wait_calls == 2


def test_rejects_invalid_report_path_without_launching_subprocess():
    with patch(
        "sandbox.docker_manager.subprocess.Popen"
    ) as mocked_popen:
        actual = _read_docker_report(
            "/usr/bin/docker",
            "nexcode-test-container",
            "/tmp/other-file.json",
        )

    assert actual is None
    mocked_popen.assert_not_called()
