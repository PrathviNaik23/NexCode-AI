
import tempfile
from pathlib import Path

from intelligence.execution_engine.models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from sandbox import DockerManager

IMAGE_ID = "sha256:6c7a1f493b00663da7d4dbebf5d14fa00d357acf573710677a0a1215762bb4e0"

security_tests = '''
import os
import socket
from pathlib import Path

def test_non_root_user():
    assert os.getuid() == 65532

def test_zero_effective_capabilities():
    status = Path("/proc/self/status").read_text()
    cap_eff = next(line for line in status.splitlines() if line.startswith("CapEff:"))
    assert int(cap_eff.split()[1], 16) == 0

def test_no_new_privileges():
    status = Path("/proc/self/status").read_text()
    nnp = next(line for line in status.splitlines() if line.startswith("NoNewPrivs:"))
    assert nnp.split()[1] == "1"

def test_tmp_is_writable():
    path = Path("/tmp/nexcode-security-probe.txt")
    path.write_text("sandbox-ok")
    assert path.read_text() == "sandbox-ok"
    path.unlink()

def test_outbound_network_is_blocked():
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2)
    except OSError:
        return
    raise AssertionError("Outbound network connection unexpectedly succeeded")
'''

with tempfile.TemporaryDirectory(prefix="nexcode-security-") as temp:
    workspace = Path(temp)
    tests = workspace / "tests"
    tests.mkdir()
    (tests / "test_security.py").write_text(security_tests)

    request = TestExecutionRequest(
        repository_root=str(workspace),
        test_paths=["tests"],
        framework=TestFramework.PYTEST,
        timeout_seconds=30,
    )

    manager = DockerManager(
        docker_binary="/Users/apple/.docker/bin/docker",
        image_id=IMAGE_ID,
    )

    result = manager.run_tests(request, workspace_root=workspace)

    print("Status:", result.status.value)
    print("Passed:", result.summary.passed)
    print("Failed:", result.summary.failed)
    print("Cleanup complete:", result.process_group_cleanup_complete)
    print("Warnings:", result.execution_warnings)
    print(result.stdout)

    if result.status.value != "passed":
        raise SystemExit("SECURITY VERIFICATION FAILED")
    if not result.output_capture_complete or not result.process_group_cleanup_complete:
        raise SystemExit("EXECUTION OR CLEANUP INCOMPLETE")

    print("DOCKER SECURITY VERIFICATION PASSED")
