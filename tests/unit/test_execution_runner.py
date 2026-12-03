import io
from subprocess import TimeoutExpired
from unittest.mock import patch
import pytest

from intelligence.execution_engine import ExecutionError, ExecutionStatus, TestExecutionRequest, run_tests
from intelligence.execution_engine import runner
from intelligence.test_engine.models import TestFramework

def request(root, timeout=2):
    (root / "test_x.py").write_text("def test_ok(): pass\n")
    return TestExecutionRequest(repository_root=str(root), test_paths=["test_x.py"], framework=TestFramework.PYTEST, timeout_seconds=timeout)

class FakeProcess:
    pid = 1234
    def __init__(self, *args, **kwargs):
        self.stdout, self.stderr = io.BytesIO(b"sample stdout"), io.BytesIO(b"sample stderr")
        self.returncode = 0
        self.timeout = False
    def wait(self, timeout=None):
        if self.timeout and timeout is not None: raise TimeoutExpired("cmd", timeout)
        return self.returncode
    def poll(self): return self.returncode

def test_runner_captures_output(tmp_path):
    with patch.object(runner.subprocess, "Popen", FakeProcess):
        result = run_tests(request(tmp_path))
    assert result.stdout == "sample stdout" and result.stderr == "sample stderr"
    assert result.status is ExecutionStatus.PASSED

def test_timeout_and_launch_error(tmp_path):
    class TimeoutProcess(FakeProcess):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs); self.timeout = True; self.returncode = -9
    with patch.object(runner.subprocess, "Popen", TimeoutProcess), patch.object(runner, "_terminate"):
        result = run_tests(request(tmp_path))
    assert result.timed_out and result.status is ExecutionStatus.TIMEOUT
    with patch.object(runner.subprocess, "Popen", side_effect=OSError("missing")):
        with pytest.raises(ExecutionError): run_tests(request(tmp_path))

def test_invalid_selector_is_rejected_before_process_creation(tmp_path):
    req = request(tmp_path).model_copy(update={"test_ids": ["../outside.py::test_run"]})
    with patch.object(runner.subprocess, "Popen") as popen:
        with pytest.raises(ExecutionError):
            run_tests(req)
    popen.assert_not_called()
