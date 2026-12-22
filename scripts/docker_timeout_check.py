
import tempfile
from pathlib import Path

from intelligence.execution_engine.models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from sandbox import DockerManager

IMAGE_ID = "sha256:6c7a1f493b00663da7d4dbebf5d14fa00d357acf573710677a0a1215762bb4e0"

with tempfile.TemporaryDirectory(prefix="nexcode-timeout-") as temp:
    workspace = Path(temp)
    tests = workspace / "tests"
    tests.mkdir()

    (tests / "test_timeout.py").write_text(
        "import time\n"
        "def test_slow_operation():\n"
        "    time.sleep(10)\n"
        "    assert True\n"
    )

    request = TestExecutionRequest(
        repository_root=str(workspace),
        test_paths=["tests"],
        framework=TestFramework.PYTEST,
        timeout_seconds=2,
    )

    manager = DockerManager(
        docker_binary="/Users/apple/.docker/bin/docker",
        image_id=IMAGE_ID,
    )

    result = manager.run_tests(request, workspace_root=workspace)

    print("Status:", result.status.value)
    print("Timed out:", result.timed_out)
    print("Duration:", result.duration_seconds)
    print("Exit code:", result.exit_code)
    print("Cleanup complete:", result.process_group_cleanup_complete)
    print("Output capture complete:", result.output_capture_complete)
    print("Warnings:", result.execution_warnings)
    print(result.stdout)

    assert result.status.value == "timeout"
    assert result.timed_out
    assert result.process_group_cleanup_complete
    assert result.output_capture_complete

    print("DOCKER TIMEOUT HANDLING PASSED")
