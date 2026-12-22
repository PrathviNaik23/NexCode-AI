
import os
import signal

import pytest
import subprocess
import sys
import time
from pathlib import Path

from sandbox.docker_manager import (
    _process_group_gone,
    _terminate_process,
)

from sandbox.docker_manager import _terminate_process


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group behavior")
def test_terminate_process_kills_surviving_group_after_leader_exits(
    monkeypatch,
):
    class FakeProcess:
        pid = 12345
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    process = FakeProcess()
    signals_sent = []
    group_alive = True

    def fake_killpg(pid, sig):
        nonlocal group_alive

        assert pid == process.pid

        if sig == signal.SIGTERM:
            signals_sent.append("SIGTERM")
        elif sig == signal.SIGKILL:
            signals_sent.append("SIGKILL")
            group_alive = False
        elif sig == 0:
            if not group_alive:
                raise ProcessLookupError()

    monkeypatch.setattr(os, "killpg", fake_killpg)

    _terminate_process(process)

    assert process.returncode == 0
    assert "SIGTERM" in signals_sent
    assert "SIGKILL" in signals_sent


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group behavior")
def test_real_child_process_is_killed_after_leader_exits(tmp_path):
    pid_file = tmp_path / "child.pid"

    child_code = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('READY', flush=True);"
        "time.sleep(60)"
    )

    parent_code = (
        "import os,subprocess,sys;"
        "child=subprocess.Popen("
        "[sys.executable,'-c',sys.argv[2]],"
        "stdout=subprocess.PIPE,text=True"
        ");"
        "assert child.stdout.readline().strip() == 'READY';"
        "open(sys.argv[1],'w').write(str(child.pid));"
        "os._exit(0)"
    )

    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            parent_code,
            str(pid_file),
            child_code,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    try:
        process.wait(timeout=5)
        child_pid = int(pid_file.read_text())

        assert process.poll() is not None

        _terminate_process(process)

        deadline = time.monotonic() + 3

        while time.monotonic() < deadline:
            if _process_group_gone(process):
                break
            time.sleep(0.05)

        assert _process_group_gone(process), (
            "The child process group survived termination"
        )

        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=3)
