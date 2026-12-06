
"""Bounded subprocess execution for explicitly selected tests.

Optional macOS Seatbelt execution is available for verified disposable workspaces.
Without the internal opt-in marker, execution is not sandboxed. On POSIX, timeout
cleanup targets the process group; on Windows, only the direct child is terminated.
"""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

from .command import ProcessLaunchError, resolve_execution_target
from .launcher import LAUNCHER_EXIT_REFUSED, launcher_argv
from .models import ExecutionStatus, TestExecutionRequest, TestRunResult
from .parser import parse_test_output


_INTERNAL_SANDBOX_REQUEST = "_NEXCODE_INTERNAL_MACOS_SANDBOX"
_MACOS_SANDBOX_EXEC = "/usr/bin/sandbox-exec"


class _BoundedReader(threading.Thread):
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


def run_tests(request: TestExecutionRequest) -> TestRunResult:
    """Execute a validated request with bounded output and a finite timeout."""
    argv, cwd, relative_working_directory = resolve_execution_target(request)

    env = {
        key: value
        for key, value in os.environ.items()
        if key in {
            "PATH", "HOME", "TMPDIR", "TEMP", "TMP",
            "LANG", "LC_ALL", "LC_CTYPE", "SystemRoot"
        }
    }
    env.update(request.environment)

    sandbox_requested = env.pop(_INTERNAL_SANDBOX_REQUEST, None) == "1"

    env.setdefault("PATH", os.defpath)
    env.setdefault("LANG", "C.UTF-8")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    started_at = datetime.now(timezone.utc)
    start = time.monotonic()

    kwargs = {
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
    }

    launch_descriptor: int | None = None
    descriptor_launch = os.name == "posix"

    if descriptor_launch:
        try:
            launch_descriptor, identity = _launch_binding(
                request, cwd, relative_working_directory
            )
        except OSError as error:
            raise ProcessLaunchError(
                f"could not open working directory for launch: {error}"
            ) from error

        start_argv = launcher_argv(
            argv, launch_descriptor, identity
        )

        if sandbox_requested:
            start_argv = _macos_sandbox_argv(
                request, start_argv
            )

        kwargs["pass_fds"] = (launch_descriptor,)
        kwargs["start_new_session"] = True

    else:
        start_argv = argv

        if sandbox_requested:
            start_argv = _macos_sandbox_argv(
                request, start_argv
            )

        kwargs["cwd"] = str(cwd)

    try:
        process = subprocess.Popen(start_argv, **kwargs)

    except OSError as error:
        raise ProcessLaunchError(
            f"could not launch test process: {error}"
        ) from error

    finally:
        if launch_descriptor is not None:
            try:
                os.close(launch_descriptor)
            except OSError:
                pass

    out_reader = _BoundedReader(
        process.stdout, request.max_stdout_bytes
    )
    err_reader = _BoundedReader(
        process.stderr, request.max_stderr_bytes
    )

    timed_out = False

    try:
        out_reader.start()
        err_reader.start()

        process.wait(timeout=request.timeout_seconds)

    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate(process)

    except BaseException:
        _terminate(process)

        if process.poll() is None:
            _kill(process)

            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

        for reader in (out_reader, err_reader):
            if reader.is_alive():
                reader.join(timeout=1)

        raise

    out_reader.join(timeout=0.25)
    err_reader.join(timeout=0.25)

    reader_was_alive = (
        out_reader.is_alive() or err_reader.is_alive()
    )

    group_complete = False
    descendants_seen = False

    if os.name == "posix":
        descendants_seen = _group_exists(process.pid)

        if descendants_seen:
            _terminate_group(process.pid)

        group_complete = not _group_exists(process.pid)

    else:
        group_complete = False

    out_reader.join(timeout=2)
    err_reader.join(timeout=2)

    capture_stalled = (
        out_reader.is_alive() or err_reader.is_alive()
    )

    if process.poll() is None:
        _kill(process)
        process.wait(timeout=2)

    duration = max(0.0, time.monotonic() - start)

    stdout = bytes(out_reader.data).decode(
        "utf-8", errors="replace"
    )
    stderr = bytes(err_reader.data).decode(
        "utf-8", errors="replace"
    )

    exit_code = process.returncode

    launcher_refused = (
        descriptor_launch
        and exit_code == LAUNCHER_EXIT_REFUSED
    )

    parsed = parse_test_output(
        request.framework, stdout, stderr
    )

    if timed_out:
        status = ExecutionStatus.TIMEOUT

    elif launcher_refused:
        status = ExecutionStatus.INCOMPLETE

    elif (
        reader_was_alive
        or capture_stalled
        or not out_reader.completed.is_set()
        or not err_reader.completed.is_set()
        or out_reader.error
        or err_reader.error
        or descendants_seen
        or not group_complete
        or out_reader.truncated
        or err_reader.truncated
    ):
        status = ExecutionStatus.INCOMPLETE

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

    if (
        parsed.collection_error
        and status not in {
            ExecutionStatus.TIMEOUT,
            ExecutionStatus.INCOMPLETE
        }
    ):
        status = ExecutionStatus.ERROR

    completed_at = datetime.now(timezone.utc)

    return TestRunResult(
        execution_id=str(uuid.uuid4()),
        status=status,
        summary=parsed.summary,
        test_results=parsed.test_results,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=out_reader.truncated,
        stderr_truncated=err_reader.truncated,
        duration_seconds=duration,
        exit_code=exit_code,
        command=argv,
        working_directory=str(cwd),
        timed_out=timed_out,
        signal=(
            -exit_code
            if exit_code is not None and exit_code < 0
            else None
        ),
        started_at=started_at,
        completed_at=completed_at,
        selected_test_count=len(request.test_ids),
        output_capture_complete=(
            out_reader.completed.is_set()
            and err_reader.completed.is_set()
            and not out_reader.error
            and not err_reader.error
            and not capture_stalled
            and not out_reader.truncated
            and not err_reader.truncated
        ),
        process_group_cleanup_complete=group_complete,
        execution_warnings=(
            []
            if (
                group_complete
                and not capture_stalled
                and not descendants_seen
                and not launcher_refused
                and out_reader.completed.is_set()
                and err_reader.completed.is_set()
                and not out_reader.error
                and not err_reader.error
                and not out_reader.truncated
                and not err_reader.truncated
            )
            else [
                "test process descendants or output capture could not be confirmed complete",
                *(
                    ["stdout reader failed"]
                    if out_reader.error else []
                ),
                *(
                    ["stderr reader failed"]
                    if err_reader.error else []
                ),
                *(
                    ["test launcher refused to start the test process"]
                    if launcher_refused else []
                ),
                *(
                    ["Windows process-tree cleanup is not available"]
                    if os.name == "nt" else []
                ),
            ]
        ),
    )


def _launch_binding(
    request: TestExecutionRequest,
    cwd: str,
    relative_working_directory: str,
) -> tuple[int, tuple[int, int]]:
    """Return an inheritable directory descriptor and its verified identity."""
    pinned = request.launch_directory_fd
    walked = False
    descriptor: int | None = None

    try:
        if pinned is None:
            descriptor = os.open(
                cwd,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
        else:
            descriptor = os.dup(pinned)

        for component in [
            part
            for part in relative_working_directory.split("/")
            if part
        ]:
            if component in {".", ".."}:
                raise ProcessLaunchError(
                    "working directory must stay inside the repository"
                )

            child = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )

            os.close(descriptor)
            descriptor = child
            walked = True

        info = os.fstat(descriptor)

        if not stat.S_ISDIR(info.st_mode):
            raise ProcessLaunchError(
                "working directory is not a directory"
            )

        recorded = (
            request.launch_directory_identity
            if pinned is not None and not walked
            else None
        )

        identity = (
            (int(recorded[0]), int(recorded[1]))
            if recorded is not None
            else (info.st_dev, info.st_ino)
        )

        return _relocate_descriptor(descriptor), identity

    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


def _relocate_descriptor(descriptor: int) -> int:
    """Move the descriptor above standard streams so it survives launch."""
    if descriptor > 2:
        return descriptor

    import fcntl

    duplicate = fcntl.fcntl(
        descriptor, fcntl.F_DUPFD, 3
    )

    os.close(descriptor)

    return duplicate


def _group_exists(group_id: int) -> bool:
    if os.name != "posix":
        return True

    try:
        if os.getpgid(group_id) != group_id:
            return False

    except ProcessLookupError:
        pass

    except PermissionError:
        return True

    try:
        os.killpg(group_id, 0)
        return True

    except ProcessLookupError:
        return False

    except PermissionError:
        return True


def _terminate_group(group_id: int) -> None:
    try:
        os.killpg(group_id, signal.SIGTERM)
    except OSError:
        return

    deadline = time.monotonic() + 0.5

    while (
        time.monotonic() < deadline
        and _group_exists(group_id)
    ):
        time.sleep(0.025)

    if _group_exists(group_id):
        try:
            os.killpg(group_id, signal.SIGKILL)
        except OSError:
            pass

    deadline = time.monotonic() + 1.0

    while (
        time.monotonic() < deadline
        and _group_exists(group_id)
    ):
        time.sleep(0.025)


def _terminate(process: subprocess.Popen) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            pass

        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass

    else:
        try:
            process.terminate()
        except OSError:
            pass

        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            _kill(process)


def _kill(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except OSError:
        pass


def _macos_sandbox_profile(repository_root: str) -> str:
    """Build a limited macOS Seatbelt profile for a disposable workspace.

    Reads remain unrestricted. Writes are allowed within the disposable
    workspace, then explicitly denied for its .git entry. Network access is
    denied by the default-deny profile. This is defense in depth, not a
    complete execution or confidentiality boundary.
    """
    if sys.platform != "darwin":
        raise ProcessLaunchError(
            "macOS Seatbelt execution is available only on macOS"
        )

    root = os.path.realpath(repository_root)
    git_entry = os.path.join(root, ".git")

    quoted_root = json.dumps(root)
    quoted_git = json.dumps(git_entry)

    return (
        "(version 1) "
        "(deny default) "
        "(allow process*) "
        "(allow file-read*) "
        '(allow file-write* (literal "/dev/null")) '
        f"(allow file-write* (subpath {quoted_root})) "
        f"(deny file-write* (subpath {quoted_git}))"
    )


def _macos_sandbox_argv(
    request: TestExecutionRequest,
    command: list[str],
) -> list[str]:
    """Wrap a test command in macOS Seatbelt, failing closed if unavailable."""
    if sys.platform != "darwin":
        raise ProcessLaunchError(
            "macOS Seatbelt execution is available only on macOS"
        )

    if (
        not os.path.isfile(_MACOS_SANDBOX_EXEC)
        or not os.access(_MACOS_SANDBOX_EXEC, os.X_OK)
    ):
        raise ProcessLaunchError(
            "macOS sandbox-exec is unavailable; refusing unrestricted test execution"
        )

    profile = _macos_sandbox_profile(
        request.repository_root
    )

    return [
        _MACOS_SANDBOX_EXEC,
        "-p",
        profile,
        *command,
    ]
