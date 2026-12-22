
"""Restricted Docker execution manager for NexCode AI."""

from __future__ import annotations

import os
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
import uuid
import io
import tarfile
import threading

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from intelligence.execution_engine.command import (
    ProcessLaunchError,
    resolve_execution_target,
)
from intelligence.execution_engine.models import (
    ExecutionStatus,
    TestExecutionRequest,
    TestRunResult,
)
from intelligence.execution_engine.parser import parse_test_output
from .pytest_reporter import parse_pytest_report
from intelligence.test_engine.models import TestFramework

from .resource_limits import ResourceLimits
from .security_policy import SecurityPolicy


_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CONTAINER_NAME = re.compile(r"nexcode-[0-9a-f]{32}\Z")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_DOCKER_CREATE_TIMEOUT_SECONDS = 30.0
_MAX_PYTEST_REPORT_BYTES = 1_000_000
_DOCKER_REPORT_COPY_TIMEOUT_SECONDS = 5.0

class DockerConfigurationError(ValueError):
    """Docker execution configuration is invalid or unsafe."""


class _BoundedReader(threading.Thread):
    """Continuously drain a subprocess stream while retaining bounded output."""

    def __init__(self, stream, limit: int):
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = limit
        self.data = bytearray()
        self.truncated = False
        self.error: str | None = None
        self.completed = threading.Event()

    def run(self) -> None:
        try:
            while True:
                block = self.stream.read(65536)
                if not block:
                    return

                remaining = self.limit - len(self.data)

                if remaining > 0:
                    self.data.extend(block[:remaining])

                if len(block) > max(remaining, 0):
                    self.truncated = True

        except Exception as error:
            self.error = type(error).__name__

        finally:
            self.completed.set()


_PYTEST_WRAPPER = (
    "import sys;"
    "sys.dont_write_bytecode=True;"
    "sys.path.insert(0,'/opt/nexcode');"
    "sys.path.insert(0,'/workspace');"
    "import pytest;"
    "from pytest_reporter import pytest_reporter_from_environment;"
    "reporter=pytest_reporter_from_environment();"
    "sys.exit(pytest.main(sys.argv[1:],plugins=[reporter]))"
)

_UNITTEST_WRAPPER = (
    "import runpy,sys;"
    "sys.dont_write_bytecode=True;"
    "sys.path.insert(0,'/workspace');"
    "sys.argv[0]='unittest';"
    "runpy.run_module('unittest',run_name='__main__')"
)


def build_container_test_command(
    request: TestExecutionRequest,
) -> tuple[list[str], str]:
    """Translate a validated host test request into a container command."""

    if not isinstance(request, TestExecutionRequest):
        raise DockerConfigurationError(
            "request must be a TestExecutionRequest"
        )

    try:
        host_argv, _cwd, relative_cwd = resolve_execution_target(request)

    except (OSError, ValueError) as error:
        raise DockerConfigurationError(
            f"invalid execution request: {error}"
        ) from error

    if request.framework is TestFramework.PYTEST:
        if len(host_argv) < 4 or host_argv[1:3] != ["-m", "pytest"]:
            raise DockerConfigurationError("unexpected pytest command shape")

        wrapper = _PYTEST_WRAPPER
        arguments = ["-p", "no:cacheprovider", *host_argv[4:]]

    elif request.framework is TestFramework.UNITTEST:
        if len(host_argv) < 3 or host_argv[1:3] != ["-m", "unittest"]:
            raise DockerConfigurationError("unexpected unittest command shape")

        wrapper = _UNITTEST_WRAPPER
        arguments = host_argv[3:]

    else:
        raise DockerConfigurationError("unsupported test framework")

    command = ["python", "-I", "-c", wrapper, *arguments]

    if any(not isinstance(arg, str) or "\x00" in arg for arg in command):
        raise DockerConfigurationError("invalid container command argument")

    return command, _container_working_directory(relative_cwd)


def build_docker_create_argv(
    *,
    docker_binary: str,
    container_name: str,
    image_id: str,
    workspace_root: str | os.PathLike[str],
    request: TestExecutionRequest,
    limits: ResourceLimits | None = None,
    policy: SecurityPolicy | None = None,
    report_path: str | None = None,
) -> list[str]:
    """Build a restrictive Docker create command without using a shell."""

    limits = limits or ResourceLimits()
    policy = policy or SecurityPolicy()

    if not isinstance(limits, ResourceLimits):
        raise DockerConfigurationError("limits must be ResourceLimits")

    if not isinstance(policy, SecurityPolicy):
        raise DockerConfigurationError("policy must be SecurityPolicy")

    if not isinstance(request, TestExecutionRequest):
        raise DockerConfigurationError("request must be a TestExecutionRequest")

    if (
        not isinstance(docker_binary, str)
        or not os.path.isabs(docker_binary)
        or "\x00" in docker_binary
    ):
        raise DockerConfigurationError(
            "Docker executable must be an absolute path"
        )

    if not _CONTAINER_NAME.fullmatch(container_name):
        raise DockerConfigurationError(
            "container name is not a generated NexCode name"
        )

    if not _IMAGE_ID.fullmatch(image_id):
        raise DockerConfigurationError(
            "sandbox image must be pinned by immutable image ID"
        )

    workspace = _validated_workspace(workspace_root)

    try:
        request_root = Path(
            request.repository_root
        ).expanduser().resolve(strict=True)

    except OSError as error:
        raise DockerConfigurationError(
            "request repository root cannot be resolved"
        ) from error

    if request_root != workspace:
        raise DockerConfigurationError(
            "request repository root must match the disposable workspace"
        )

    command, working_directory = build_container_test_command(request)
    if request.framework is TestFramework.PYTEST:
        if report_path is None:
            report_path = f"/tmp/nexcode-report-{uuid.uuid4().hex}.json"

        if (
            not isinstance(report_path, str)
            or not re.fullmatch(
                r"/tmp/nexcode-report-[0-9a-f]{32}\.json",
                report_path,
            )
        ):
            raise DockerConfigurationError("invalid pytest report path")

    if "," in str(workspace):
        raise DockerConfigurationError(
            "workspace paths containing commas cannot be mounted safely"
        )

    tmpfs = (
        f"/tmp:rw,noexec,nosuid,nodev,"
        f"size={limits.tmpfs_size_bytes},"
        f"uid={policy.run_as_uid},gid={policy.run_as_gid}"
    )

    mount = (
        f"type=bind,src={workspace},"
        f"dst={policy.workspace_mount_target}"
    )

    return [
        docker_binary,
        "create",
        "--name", container_name,
        "--init",
        "--network", policy.network_mode,
        "--memory", str(limits.memory_bytes),
        "--memory-swap", str(limits.memory_bytes),
        "--cpus", f"{limits.cpus:g}",
        "--pids-limit", str(limits.pids_limit),
        "--read-only",
        "--tmpfs", tmpfs,
        "--user", f"{policy.run_as_uid}:{policy.run_as_gid}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--mount", mount,
        "--workdir", working_directory,
        "--env", "HOME=/tmp",
        "--env", "TMPDIR=/tmp",
        "--env", "TEMP=/tmp",
        "--env", "TMP=/tmp",
        "--env", "LANG=C.UTF-8",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONUNBUFFERED=1",
        *(
            ["--env", f"NEXCODE_PYTEST_REPORT={report_path}"]
            if request.framework is TestFramework.PYTEST
            else []
        ),
        image_id,
        *command,
    ]


def _read_docker_report(
    docker_binary: str,
    container_ref: str,
    report_path: str,
) -> bytes | None:
    """Retrieve a bounded pytest report from a stopped container."""

    if not re.fullmatch(
        r"/tmp/nexcode-report-[0-9a-f]{32}\.json",
        report_path,
    ):
        return None

    max_archive_bytes = _MAX_PYTEST_REPORT_BYTES + 65536
    chunks: list[bytes] = []
    total_bytes = 0
    too_large = threading.Event()
    read_failed = threading.Event()

    try:
        process = subprocess.Popen(
            [
                docker_binary,
                "cp",
                f"{container_ref}:{report_path}",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None

    if process.stdout is None:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None

    def read_output() -> None:
        nonlocal total_bytes

        try:
            while True:
                chunk = process.stdout.read(65536)
                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > max_archive_bytes:
                    too_large.set()
                    process.kill()
                    break

                chunks.append(chunk)
        except Exception:
            read_failed.set()
            try:
                process.kill()
            except OSError:
                pass

    reader = threading.Thread(
        target=read_output,
        name="nexcode-docker-report-reader",
        daemon=True,
    )
    reader.start()

    try:
        process.wait(timeout=_DOCKER_REPORT_COPY_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
        reader.join(timeout=1)
        return None

    reader.join(timeout=1)

    if reader.is_alive() or too_large.is_set() or read_failed.is_set():
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
        reader.join(timeout=1)
        return None

    if process.returncode != 0:
        return None

    archive_bytes = b"".join(chunks)

    if len(archive_bytes) > max_archive_bytes:
        return None

    try:
        with tarfile.open(
            fileobj=io.BytesIO(archive_bytes),
            mode="r:",
        ) as archive:
            members = archive.getmembers()

            if len(members) != 1:
                return None

            member = members[0]

            if (
                not member.isfile()
                or member.name != Path(report_path).name
                or member.size > _MAX_PYTEST_REPORT_BYTES
            ):
                return None

            extracted = archive.extractfile(member)

            if extracted is None:
                return None

            data = extracted.read(_MAX_PYTEST_REPORT_BYTES + 1)

            if len(data) != member.size:
                return None

            if len(data) > _MAX_PYTEST_REPORT_BYTES:
                return None

            return data

    except (tarfile.TarError, OSError, ValueError):
        return None


class DockerManager:
    """Create, execute, monitor and remove restricted test containers."""

    def __init__(
        self,
        *,
        image_id: str,
        docker_binary: str | None = None,
        limits: ResourceLimits | None = None,
        policy: SecurityPolicy | None = None,
    ):
        if not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id):
            raise DockerConfigurationError(
                "image_id must be an immutable Docker image ID"
            )

        if docker_binary is None:
            resolved_binary = shutil.which("docker")
        elif isinstance(docker_binary, str) and os.path.isabs(docker_binary):
            resolved_binary = docker_binary
        elif isinstance(docker_binary, str) and "\x00" not in docker_binary:
            resolved_binary = shutil.which(docker_binary)
        else:
            resolved_binary = None

        if not resolved_binary or not os.path.isabs(resolved_binary):
            raise DockerConfigurationError(
                "Docker CLI executable could not be resolved"
            )

        self.docker_binary = resolved_binary
        self.image_id = image_id
        self.limits = limits or ResourceLimits()
        self.policy = policy or SecurityPolicy()

        if not isinstance(self.limits, ResourceLimits):
            raise DockerConfigurationError("invalid resource limits")

        if not isinstance(self.policy, SecurityPolicy):
            raise DockerConfigurationError("invalid security policy")

    def run_tests(
        self,
        request: TestExecutionRequest,
        *,
        workspace_root: str | os.PathLike[str],
    ) -> TestRunResult:
        """Execute tests in a restricted container and always attempt cleanup."""

        if not isinstance(request, TestExecutionRequest):
            raise DockerConfigurationError("invalid execution request")

        test_command, working_directory = build_container_test_command(request)

        timeout_seconds = min(
            request.timeout_seconds,
            self.limits.timeout_seconds,
        )

        stdout_limit = min(
            request.max_stdout_bytes,
            self.limits.max_stdout_bytes,
        )

        stderr_limit = min(
            request.max_stderr_bytes,
            self.limits.max_stderr_bytes,
        )

        started_at = None
        start_time = None
        deadline = None

        container_name = f"nexcode-{uuid.uuid4().hex}"
        container_ref = container_name

        report_path = None

        if request.framework is TestFramework.PYTEST:
            report_path = f"/tmp/nexcode-report-{uuid.uuid4().hex}.json"


        create_argv = build_docker_create_argv(
            docker_binary=self.docker_binary,
            container_name=container_name,
            image_id=self.image_id,
            workspace_root=workspace_root,
            request=request,
            limits=self.limits,
            policy=self.policy,
            report_path=report_path,
        )

        process = None
        out_reader = None
        err_reader = None

        container_created = False
        container_removed = False
        process_group_complete = True
        timed_out = False
        exit_code = None
        launch_error = None
        report_data = None

        try:
            # Container creation is setup, not test execution. Give the Docker
            # daemon its own bounded startup window so a short test timeout
            # (for example, two seconds) cannot expire during `docker create`.
            try:
                created = subprocess.run(
                    create_argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    shell=False,
                    timeout=_DOCKER_CREATE_TIMEOUT_SECONDS,
                    check=False,
                )

            except subprocess.TimeoutExpired as error:
                raise ProcessLaunchError(
                    "Docker container creation timed out"
                ) from error

            except OSError as error:
                raise ProcessLaunchError(
                    f"could not launch Docker create: {error}"
                ) from error

            if created.returncode != 0:
                message = (created.stderr or "")[:4096]
                raise ProcessLaunchError(
                    f"Docker container creation failed: {message}"
                )

            returned_id = (created.stdout or "").strip()

            if not _CONTAINER_ID.fullmatch(returned_id):
                raise ProcessLaunchError(
                    "Docker returned an invalid container ID"
                )

            container_ref = returned_id
            container_created = True

            # Start the requested test timeout only after the container has
            # been created successfully. Time spent waiting for Docker setup
            # therefore does not consume the test's execution budget.
            start_time = time.monotonic()
            deadline = start_time + timeout_seconds
            started_at = datetime.now(timezone.utc)

            start_argv = [
                self.docker_binary,
                "start",
                "--attach",
                container_ref,
            ]

            try:
                process = subprocess.Popen(
                    start_argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                    start_new_session=(os.name == "posix"),
                    close_fds=True,
                )

            except OSError as error:
                raise ProcessLaunchError(
                    f"could not launch Docker start: {error}"
                ) from error

            out_reader = _BoundedReader(
                process.stdout,
                stdout_limit,
            )
            err_reader = _BoundedReader(
                process.stderr,
                stderr_limit,
            )

            out_reader.start()
            err_reader.start()

            remaining = deadline - time.monotonic()

            if remaining <= 0:
                timed_out = True
                _terminate_process(process)
            else:
                try:
                    process.wait(timeout=remaining)

                except subprocess.TimeoutExpired:
                    timed_out = True
                    _terminate_process(process)

            exit_code = process.poll()

        except ProcessLaunchError as error:
            launch_error = error

        except BaseException:
            if process is not None and process.poll() is None:
                _terminate_process(process)
            raise

        finally:
            if process is not None and process.poll() is None:
                _terminate_process(process)

            if process is not None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    _kill_process(process)

            if out_reader is not None:
                out_reader.join(timeout=2)

            if err_reader is not None:
                err_reader.join(timeout=2)

            if process is not None:
                process_group_complete = _process_group_gone(process)

            # Docker can copy files from a stopped container. Retrieve the
            # bounded report before removal, while the container still exists.
            if container_created and report_path is not None:
                try:
                    report_data = _read_docker_report(
                        self.docker_binary,
                        container_ref,
                        report_path,
                    )
                except Exception:
                    # Report retrieval is optional; it must never bypass the
                    # container cleanup below.
                    report_data = None

            # Remove only the container created under this generated identity.
            # If creation timed out, the generated name may identify a container
            # created just before the Docker CLI timed out.
            if container_created or launch_error is not None:
                container_removed = self._remove_container(container_ref)

        if launch_error is not None:
            raise launch_error

        stdout = (
            bytes(out_reader.data).decode("utf-8", errors="replace")
            if out_reader is not None else ""
        )

        stderr = (
            bytes(err_reader.data).decode("utf-8", errors="replace")
            if err_reader is not None else ""
        )

        capture_complete = (
            out_reader is not None
            and err_reader is not None
            and out_reader.completed.is_set()
            and err_reader.completed.is_set()
            and not out_reader.is_alive()
            and not err_reader.is_alive()
            and not out_reader.error
            and not err_reader.error
            and not out_reader.truncated
            and not err_reader.truncated
        )

        parsed = parse_test_output(
            request.framework,
            stdout,
            stderr,
        )

        if request.framework is TestFramework.PYTEST and report_data is not None:
            structured = parse_pytest_report(report_data)
            if structured is not None:
                parsed = structured

        cleanup_complete = (
            container_removed and process_group_complete
        )

        if timed_out:
            status = ExecutionStatus.TIMEOUT

        elif not cleanup_complete or not capture_complete:
            status = ExecutionStatus.INCOMPLETE

        elif parsed.collection_error:
            status = ExecutionStatus.ERROR

        elif exit_code == 0:
            if parsed.summary.failed or parsed.summary.errors:
                status = ExecutionStatus.FAILED

            elif parsed.summary.skipped and not parsed.summary.passed:
                status = ExecutionStatus.SKIPPED

            else:
                status = ExecutionStatus.PASSED

        elif parsed.summary.failed or parsed.summary.errors:
            status = ExecutionStatus.FAILED

        else:
            status = ExecutionStatus.ERROR

        warnings = []

        if not container_removed:
            warnings.append("Docker container removal could not be confirmed")

        if not process_group_complete:
            warnings.append("Docker CLI process group cleanup is incomplete")

        if not capture_complete:
            warnings.append("Docker output capture was incomplete")

        if out_reader is not None and out_reader.truncated:
            warnings.append("stdout was truncated")

        if err_reader is not None and err_reader.truncated:
            warnings.append("stderr was truncated")

        if out_reader is not None and out_reader.error:
            warnings.append("stdout reader failed")

        if err_reader is not None and err_reader.error:
            warnings.append("stderr reader failed")

        if timed_out:
            warnings.append("Docker test execution timed out")

        completed_at = datetime.now(timezone.utc)

        try:
            _, cwd, _ = resolve_execution_target(request)
            host_working_directory = str(cwd)

        except (OSError, ValueError):
            host_working_directory = str(workspace_root)

        return TestRunResult(
            execution_id=str(uuid.uuid4()),
            status=status,
            summary=parsed.summary,
            test_results=parsed.test_results,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=(
                out_reader.truncated if out_reader is not None else False
            ),
            stderr_truncated=(
                err_reader.truncated if err_reader is not None else False
            ),
            duration_seconds=max(
                0.0,
                time.monotonic() - start_time,
            ),
            exit_code=exit_code,
            command=test_command,
            working_directory=host_working_directory,
            timed_out=timed_out,
            signal=(
                -exit_code
                if exit_code is not None and exit_code < 0
                else None
            ),
            started_at=started_at,
            completed_at=completed_at,
            selected_test_count=len(request.test_ids),
            output_capture_complete=bool(capture_complete),
            process_group_cleanup_complete=cleanup_complete,
            execution_warnings=warnings,
        )

    def _remove_container(self, container_ref: str) -> bool:
        """Force-remove a generated container reference."""

        if not (
            _CONTAINER_ID.fullmatch(container_ref)
            or _CONTAINER_NAME.fullmatch(container_ref)
        ):
            return False

        try:
            result = subprocess.run(
                [
                    self.docker_binary,
                    "rm",
                    "--force",
                    container_ref,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                timeout=15,
                check=False,
            )

        except (OSError, subprocess.TimeoutExpired):
            return False

        return result.returncode == 0


def _validated_workspace(
    workspace_root: str | os.PathLike[str],
) -> Path:
    """Validate an absolute, real workspace directory."""

    try:
        raw = Path(workspace_root)

        if not raw.is_absolute():
            raise DockerConfigurationError(
                "workspace path must be absolute"
            )

        raw_info = os.lstat(raw)

        if (
            stat.S_ISLNK(raw_info.st_mode)
            or not stat.S_ISDIR(raw_info.st_mode)
        ):
            raise DockerConfigurationError(
                "workspace must be a real directory, not a symlink"
            )

        resolved = raw.resolve(strict=True)
        resolved_info = resolved.stat()

    except OSError as error:
        raise DockerConfigurationError(
            f"workspace cannot be inspected: {error}"
        ) from error

    if (
        raw_info.st_dev,
        raw_info.st_ino,
    ) != (
        resolved_info.st_dev,
        resolved_info.st_ino,
    ):
        raise DockerConfigurationError(
            "workspace identity changed during validation"
        )

    return resolved


def _container_working_directory(relative: str) -> str:
    """Convert a repository-relative path into a safe container path."""

    if not isinstance(relative, str) or "\x00" in relative:
        raise DockerConfigurationError(
            "working directory is invalid"
        )

    if relative in {"", "."}:
        return "/workspace"

    path = PurePosixPath(relative)

    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise DockerConfigurationError(
            "working directory escapes the workspace"
        )

    return f"/workspace/{path.as_posix()}"



def _terminate_process(process: subprocess.Popen) -> None:
    """Terminate the managed process and ensure its process group is gone."""

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            pass
    else:
        try:
            process.terminate()
        except OSError:
            pass

    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass

    # The process-group leader may have exited while child processes remain.
    # Check the group independently before deciding cleanup is complete.
    if os.name == "posix":
        if not _process_group_gone(process):
            _kill_process(process)
    elif process.poll() is None:
        _kill_process(process)

    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        _kill_process(process)

        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _kill_process(process: subprocess.Popen) -> None:
    """Forcefully terminate a Docker CLI process group."""

    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except OSError:
        pass


def _process_group_gone(process: subprocess.Popen) -> bool:
    """Check whether the Docker CLI process group has disappeared."""

    if process.poll() is None:
        return False

    if os.name != "posix":
        return True

    try:
        os.killpg(process.pid, 0)
        return False

    except ProcessLookupError:
        return True

    except PermissionError:
        return False

    except OSError:
        return False
