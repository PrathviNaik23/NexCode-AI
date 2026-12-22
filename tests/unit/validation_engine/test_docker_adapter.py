import pytest

from intelligence.execution_engine.models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from intelligence.validation_engine import docker_adapter
from sandbox.docker_manager import DockerConfigurationError


@pytest.fixture
def request_config(tmp_path):
    return TestExecutionRequest(
        repository_root=str(tmp_path),
        test_paths=["tests"],
        framework=TestFramework.PYTEST,
        environment={
            "PATH": "/host/bin",
            "HOME": "/host/home",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        },
    )


def test_missing_image_configuration_fails_closed(
    request_config, tmp_path, monkeypatch
):
    monkeypatch.delenv("NEXCODE_DOCKER_IMAGE", raising=False)

    with pytest.raises(DockerConfigurationError):
        docker_adapter.run_docker_tests(
            request_config,
            workspace_root=tmp_path,
        )


def test_relative_workspace_is_rejected(
    request_config, monkeypatch
):
    monkeypatch.setenv(
        "NEXCODE_DOCKER_IMAGE",
        "sha256:" + "a" * 64,
    )

    with pytest.raises(DockerConfigurationError):
        docker_adapter.run_docker_tests(
            request_config,
            workspace_root="relative-workspace",
        )


def test_symlink_workspace_is_rejected(
    request_config, tmp_path, monkeypatch
):
    monkeypatch.setenv(
        "NEXCODE_DOCKER_IMAGE",
        "sha256:" + "a" * 64,
    )

    real_workspace = tmp_path / "real"
    real_workspace.mkdir()

    link = tmp_path / "workspace-link"
    link.symlink_to(real_workspace, target_is_directory=True)

    with pytest.raises(DockerConfigurationError):
        docker_adapter.run_docker_tests(
            request_config,
            workspace_root=link,
        )


def test_request_is_sanitized_before_docker_execution(
    request_config, tmp_path, monkeypatch
):
    image_id = "sha256:" + "b" * 64
    docker_binary = "/usr/bin/docker"
    monkeypatch.setenv("NEXCODE_DOCKER_IMAGE", image_id)
    monkeypatch.setenv("NEXCODE_DOCKER_BINARY", docker_binary)

    captured = {}

    class FakeDockerManager:
        def __init__(self, **kwargs):
            captured["manager"] = kwargs

        def run_tests(self, request, *, workspace_root):
            captured["request"] = request
            captured["workspace"] = workspace_root
            return "docker-result"

    monkeypatch.setattr(
        docker_adapter,
        "DockerManager",
        FakeDockerManager,
    )

    result = docker_adapter.run_docker_tests(
        request_config,
        workspace_root=tmp_path,
    )

    assert result == "docker-result"
    assert captured["manager"]["image_id"] == image_id
    assert captured["manager"]["docker_binary"] == docker_binary
    assert captured["workspace"] == tmp_path

    container_request = captured["request"]
    assert container_request.repository_root == str(tmp_path)
    assert container_request.environment == {
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    assert container_request.launch_directory_fd is None
    assert container_request.launch_directory_identity is None
    assert container_request.test_paths == request_config.test_paths
    assert container_request.framework == request_config.framework
