import pytest

from intelligence.execution_engine.models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework
from sandbox import ResourceLimits, SecurityPolicy
from sandbox.docker_manager import (
    DockerConfigurationError,
    build_container_test_command,
    build_docker_create_argv,
)


IMAGE_ID = "sha256:" + ("a" * 64)
CONTAINER_NAME = "nexcode-" + ("b" * 32)


@pytest.fixture
def repository(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_sample.py").write_text(
        "def test_example():\n    assert True\n"
    )
    return tmp_path


def make_request(repository, framework=TestFramework.PYTEST):
    return TestExecutionRequest(
        repository_root=str(repository),
        test_paths=["tests"],
        framework=framework,
    )


def make_docker_argv(repository, request=None, **overrides):
    request = request or make_request(repository)

    arguments = {
        "docker_binary": "/usr/bin/docker",
        "container_name": CONTAINER_NAME,
        "image_id": IMAGE_ID,
        "workspace_root": str(repository),
        "request": request,
        "limits": ResourceLimits(),
        "policy": SecurityPolicy(),
    }
    arguments.update(overrides)

    return build_docker_create_argv(**arguments)


def test_pytest_command_uses_isolated_container_python(repository):
    request = make_request(repository)

    command, workdir = build_container_test_command(request)

    assert command[:2] == ["python", "-I"]
    assert "pytest" in command[3]
    assert "./tests" in command
    assert workdir == "/workspace"


def test_unittest_command_uses_isolated_container_python(repository):
    request = make_request(repository, TestFramework.UNITTEST)

    command, workdir = build_container_test_command(request)

    assert command[:2] == ["python", "-I"]
    assert "unittest" in command[3]
    assert workdir == "/workspace"


def test_docker_command_has_required_security_controls(repository):
    argv = make_docker_argv(repository)

    assert "--network" in argv
    assert argv[argv.index("--network") + 1] == "none"

    assert "--read-only" in argv
    assert "--cap-drop" in argv
    assert argv[argv.index("--cap-drop") + 1] == "ALL"

    assert "--security-opt" in argv
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"

    assert "--user" in argv
    assert argv[argv.index("--user") + 1] == "65532:65532"


def test_only_one_workspace_mount_is_created(repository):
    argv = make_docker_argv(repository)

    mounts = [
        argv[index + 1]
        for index, value in enumerate(argv[:-1])
        if value in {"--mount", "-v", "--volume"}
    ]

    assert len(mounts) == 1
    assert str(repository) in mounts[0]
    assert "dst=/workspace" in mounts[0]


def test_container_uses_memory_cpu_and_pid_limits(repository):
    limits = ResourceLimits(
        cpus=1.5,
        memory_bytes=256 * 1024 * 1024,
        pids_limit=32,
    )

    argv = make_docker_argv(repository, limits=limits)

    assert argv[argv.index("--cpus") + 1] == "1.5"
    assert argv[argv.index("--memory") + 1] == str(256 * 1024 * 1024)
    assert argv[argv.index("--memory-swap") + 1] == str(256 * 1024 * 1024)
    assert argv[argv.index("--pids-limit") + 1] == "32"


def test_image_must_be_pinned_by_image_id(repository):
    with pytest.raises(DockerConfigurationError):
        make_docker_argv(repository, image_id="python:latest")


def test_container_name_must_be_generated(repository):
    with pytest.raises(DockerConfigurationError):
        make_docker_argv(repository, container_name="untrusted-container")


def test_workspace_must_match_request_root(repository, tmp_path):
    other = tmp_path / "other"
    other.mkdir()

    with pytest.raises(DockerConfigurationError):
        make_docker_argv(repository, workspace_root=str(other))


def test_workspace_symlink_is_rejected(repository, tmp_path):
    link = tmp_path / "workspace-link"
    link.symlink_to(repository, target_is_directory=True)

    with pytest.raises(DockerConfigurationError):
        make_docker_argv(link)


def test_workspace_path_with_comma_is_rejected(tmp_path):
    repository = tmp_path / "workspace,unsafe"
    repository.mkdir()
    (repository / "tests").mkdir()
    (repository / "tests" / "test_sample.py").write_text(
        "def test_example():\n    assert True\n"
    )

    request = make_request(repository)

    with pytest.raises(DockerConfigurationError):
        make_docker_argv(repository, request=request)


def test_docker_binary_must_be_absolute(repository):
    with pytest.raises(DockerConfigurationError):
        make_docker_argv(repository, docker_binary="docker")


def test_manager_resolves_docker_command_through_path(monkeypatch):
    from sandbox.docker_manager import DockerManager

    monkeypatch.setattr(
        "sandbox.docker_manager.shutil.which",
        lambda command: "/opt/bin/docker" if command == "docker" else None,
    )

    manager = DockerManager(
        image_id="sha256:" + "a" * 64,
        docker_binary="docker",
    )

    assert manager.docker_binary == "/opt/bin/docker"


def test_no_privileged_or_docker_socket_options(repository):
    argv = make_docker_argv(repository)

    assert "--privileged" not in argv
    assert "/var/run/docker.sock" not in argv
    assert "--network=host" not in argv
