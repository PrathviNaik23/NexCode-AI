
"""Tests for sandbox security policies and resource limits."""

import pytest
from pydantic import ValidationError

from sandbox import ResourceLimits, SecurityPolicy


def test_resource_limits_have_safe_defaults():
    limits = ResourceLimits()

    assert limits.cpus == 1.0
    assert limits.memory_bytes == 512 * 1024 * 1024
    assert limits.pids_limit == 64
    assert limits.timeout_seconds == 120.0
    assert limits.tmpfs_size_bytes == 64 * 1024 * 1024


def test_resource_limits_reject_zero_cpu():
    with pytest.raises(ValidationError):
        ResourceLimits(cpus=0.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_resource_limits_reject_non_finite_cpu(value):
    with pytest.raises(ValidationError):
        ResourceLimits(cpus=value)


def test_resource_limits_reject_excessive_cpu():
    with pytest.raises(ValidationError):
        ResourceLimits(cpus=5.0)


def test_resource_limits_reject_insufficient_memory():
    with pytest.raises(ValidationError):
        ResourceLimits(memory_bytes=1024)


def test_resource_limits_reject_excessive_processes():
    with pytest.raises(ValidationError):
        ResourceLimits(pids_limit=513)


def test_resource_limits_reject_excessive_timeout():
    with pytest.raises(ValidationError):
        ResourceLimits(timeout_seconds=3601.0)


def test_resource_limits_reject_tmpfs_larger_than_memory():
    with pytest.raises(ValidationError):
        ResourceLimits(
            memory_bytes=64 * 1024 * 1024,
            tmpfs_size_bytes=64 * 1024 * 1024,
        )


def test_resource_limits_reject_unknown_fields():
    with pytest.raises(ValidationError):
        ResourceLimits(unrestricted=True)


def test_resource_limits_are_immutable():
    limits = ResourceLimits()

    with pytest.raises(ValidationError):
        limits.pids_limit = 128


def test_security_policy_has_required_defaults():
    policy = SecurityPolicy()

    assert policy.network_mode == "none"
    assert policy.read_only_rootfs is True
    assert policy.run_as_uid == 65532
    assert policy.run_as_gid == 65532
    assert policy.drop_all_capabilities is True
    assert policy.no_new_privileges is True
    assert policy.privileged is False
    assert policy.mount_docker_socket is False
    assert policy.allow_additional_mounts is False
    assert policy.workspace_mount_target == "/workspace"


@pytest.mark.parametrize(
    "override",
    [
        {"network_mode": "bridge"},
        {"read_only_rootfs": False},
        {"run_as_uid": 0},
        {"run_as_gid": 0},
        {"drop_all_capabilities": False},
        {"no_new_privileges": False},
        {"privileged": True},
        {"mount_docker_socket": True},
        {"allow_additional_mounts": True},
        {"workspace_mount_target": "/"},
    ],
)
def test_security_policy_rejects_unsafe_overrides(override):
    with pytest.raises(ValidationError):
        SecurityPolicy(**override)


def test_security_policy_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        SecurityPolicy(host_network=True)


def test_security_policy_is_immutable():
    policy = SecurityPolicy()

    with pytest.raises(ValidationError):
        policy.network_mode = "bridge"
