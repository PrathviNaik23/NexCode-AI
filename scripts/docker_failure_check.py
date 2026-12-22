
import tempfile
from pathlib import Path

from intelligence.execution_engine.models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from sandbox import DockerManager

IMAGE_ID = "sha256:6c7a1f493b00663da7d4dbebf5d14fa00d357acf573710677a0a1215762bb4e0"

with tempfile.TemporaryDirectory(prefix="nexcode-failure-") as temp:
    workspace = Path(temp)
    tests = workspace / "tests"
    tests.mkdir()

    (tests / "test_failure.py").write_text(
        "def test_expected_failure():\n"
        "    assert 2 + 2 == 5\n"
    )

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
    print("Exit code:", result.exit_code)
    print("Cleanup complete:", result.process_group_cleanup_complete)
    print("Warnings:", result.execution_warnings)
    print(result.stdout)

    assert result.status.value == "failed"
    assert result.summary.failed == 1
    assert result.exit_code != 0
    assert result.process_group_cleanup_complete
    assert result.output_capture_complete

    print("DOCKER FAILURE HANDLING PASSED")
