"""Bounded subprocess execution for explicitly selected tests.

This is not a sandbox: repository code runs with the current user's OS privileges.
On POSIX, timeout cleanup targets the newly created process group. On Windows,
timeout cleanup targets only the direct child; descendants may remain running.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

from .command import ProcessLaunchError, build_execution_command
from .models import ExecutionStatus, TestExecutionRequest, TestRunResult
from .parser import parse_test_output


class _BoundedReader(threading.Thread):
    def __init__(self, stream, limit: int):
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def run(self) -> None:
        while True:
            block = self.stream.read(65536)
            if not block:
                return
            remaining = self.limit - len(self.data)
            if remaining > 0:
                self.data.extend(block[:remaining])
            if len(block) > max(remaining, 0):
                self.truncated = True


def run_tests(request: TestExecutionRequest) -> TestRunResult:
    """Execute a validated request with bounded output and a finite timeout.

    POSIX timeout handling signals the process group. Windows currently terminates
    only the direct child; cleanup of descendant processes is not guaranteed.
    """
    argv, cwd = build_execution_command(request)
    env = {key: value for key, value in os.environ.items() if key in {"PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "SystemRoot"}}
    env.update(request.environment)
    env.setdefault("PATH", os.defpath)
    env.setdefault("LANG", "C.UTF-8")
    started_at = datetime.now(timezone.utc)
    start = time.monotonic()
    kwargs = {"cwd": cwd, "env": env, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "shell": False}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(argv, **kwargs)
    except OSError as error:
        raise ProcessLaunchError(f"could not launch test process: {error}") from error
    out_reader = _BoundedReader(process.stdout, request.max_stdout_bytes)
    err_reader = _BoundedReader(process.stderr, request.max_stderr_bytes)
    out_reader.start(); err_reader.start()
    timed_out = False
    try:
        process.wait(timeout=request.timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate(process)
    out_reader.join(timeout=2); err_reader.join(timeout=2)
    if process.poll() is None:
        _kill(process)
        process.wait(timeout=2)
    duration = max(0.0, time.monotonic() - start)
    stdout = bytes(out_reader.data).decode("utf-8", errors="replace")
    stderr = bytes(err_reader.data).decode("utf-8", errors="replace")
    exit_code = process.returncode
    parsed = parse_test_output(request.framework, stdout, stderr)
    if timed_out:
        status = ExecutionStatus.TIMEOUT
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
    if parsed.collection_error:
        status = ExecutionStatus.ERROR
    completed_at = datetime.now(timezone.utc)
    return TestRunResult(
        execution_id=str(uuid.uuid4()), status=status, summary=parsed.summary,
        test_results=parsed.test_results, stdout=stdout, stderr=stderr,
        stdout_truncated=out_reader.truncated, stderr_truncated=err_reader.truncated,
        duration_seconds=duration, exit_code=exit_code, command=argv,
        working_directory=cwd, timed_out=timed_out,
        signal=-exit_code if exit_code is not None and exit_code < 0 else None,
        started_at=started_at, completed_at=completed_at,
        selected_test_count=len(request.test_ids),
    )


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
        # Kill remaining descendants too, even if the group leader exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    else:
        # Windows has no process-tree cleanup here: terminate only the direct child.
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
