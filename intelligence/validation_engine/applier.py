"""Apply validated patches using descriptor-relative, no-follow operations."""
from __future__ import annotations

import hashlib
import os
import secrets
import stat
from pathlib import Path

from intelligence.repair_engine.models import GeneratedPatch, RepairActionType
from intelligence.repair_engine.validator import _candidate_text, _validate_hunks

from .workspace import (WorkspaceError, _open_directory, assert_no_unsupported_metadata,
                        require_secure_fs)


# Added files carry no validated mode field, so they receive a fixed
# non-executable default. Executable additions are not claimed as supported.
ADDED_FILE_MODE = 0o644


class PatchApplicationError(ValueError):
    """Patch no longer matches its validated original or cannot be safely applied."""


def apply_patch(patch: GeneratedPatch, workspace: Path, original_hashes: dict[str, str]) -> None:
    """Apply patch paths relative to an open workspace descriptor."""
    try:
        require_secure_fs()
        root = Path(os.path.abspath(workspace))
        root_fd = _open_directory(root)
    except (OSError, WorkspaceError) as error:
        raise PatchApplicationError("secure patch application is unavailable") from error
    try:
        assert_no_unsupported_metadata(root_fd)
        for item in patch.files:
            components = item.file_path.split("/")
            if not components or any(part in {"", ".", ".."} for part in components):
                raise PatchApplicationError("patch path is not normalized")
            parent_fd = _open_parent(root_fd, components[:-1])
            try:
                _verify_parent_attached(root_fd, components[:-1], parent_fd)
                name = components[-1]
                if item.operation is RepairActionType.ADD_FILE:
                    _add_file(parent_fd, name, (item.new_file_content or "").encode("utf-8"))
                    _verify_parent_attached(root_fd, components[:-1], parent_fd)
                    continue
                file_fd = _open_regular(parent_fd, name)
                try:
                    before = os.fstat(file_fd)
                    data = _read_all(file_fd)
                    after = os.fstat(file_fd)
                    if not _same_file_version(before, after) or after.st_nlink != 1:
                        raise PatchApplicationError("patch target changed while being read")
                    expected_hash = original_hashes.get(item.file_path)
                    if not expected_hash or hashlib.sha256(data).hexdigest() != expected_hash:
                        raise PatchApplicationError("workspace original content differs from validated content")
                    text = data.decode("utf-8")
                    if item.expected_original_sha256 and hashlib.sha256(data).hexdigest() != item.expected_original_sha256:
                        raise PatchApplicationError("original content hash does not match patch")
                    if item.expected_original_content is not None and text != item.expected_original_content:
                        raise PatchApplicationError("original content does not match patch")
                    _ensure_same_name(parent_fd, name, before)
                    if item.operation is RepairActionType.DELETE_FILE:
                        _verify_parent_attached(root_fd, components[:-1], parent_fd)
                        os.unlink(name, dir_fd=parent_fd)
                    else:
                        _validate_hunks(text, item.hunks, item.file_path)
                        candidate = _candidate_text(text, item.hunks).encode("utf-8")
                        _replace_file(root_fd, components[:-1], parent_fd, name, candidate, before, expected_hash)
                finally:
                    os.close(file_fd)
            finally:
                os.close(parent_fd)
    except PatchApplicationError:
        raise
    except (OSError, UnicodeError, ValueError) as error:
        raise PatchApplicationError("patch could not be safely applied") from error
    finally:
        os.close(root_fd)


def _open_parent(root_fd: int, components: list[str]) -> int:
    current = os.dup(root_fd)
    try:
        assert_no_unsupported_metadata(current)
        for component in components:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            try:
                assert_no_unsupported_metadata(child)
            except Exception:
                os.close(child)
                raise
            os.close(current)
            current = child
        return current
    except Exception as error:
        os.close(current)
        raise PatchApplicationError("patch contains an unsafe or missing parent directory") from error


def _open_regular(parent_fd: int, name: str) -> int:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    except OSError as error:
        raise PatchApplicationError("patch target is missing or unsafe") from error
    try:
        assert_no_unsupported_metadata(fd)
        info = os.fstat(fd)
    except Exception:
        os.close(fd)
        raise
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise PatchApplicationError("patch target is not an independent regular file")
    return fd


def _add_file(parent_fd: int, name: str, data: bytes) -> None:
    assert_no_unsupported_metadata(parent_fd)
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd)
    try:
        _write_all(fd, data)
        os.fchmod(fd, ADDED_FILE_MODE)
        assert_no_unsupported_metadata(fd)
        assert_no_unsupported_metadata(parent_fd)
    except Exception:
        try:
            os.unlink(name, dir_fd=parent_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def _replace_file(root_fd: int, parent_components: list[str], parent_fd: int, name: str,
                  data: bytes, expected, expected_hash: str) -> None:
    temp_name = f".nexcode-patch-{secrets.token_hex(16)}"
    try:
        assert_no_unsupported_metadata(parent_fd)
        fd = os.open(temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=parent_fd)
        try:
            assert_no_unsupported_metadata(fd)
            _write_all(fd, data)
            # Keep patched ordinary rwx semantics, while normalizing special
            # bits and refusing ACLs/xattrs that cannot be safely preserved.
            os.fchmod(fd, stat.S_IMODE(expected.st_mode) & 0o777)
            assert_no_unsupported_metadata(fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        _ensure_same_name(parent_fd, name, expected)
        current_fd = _open_regular(parent_fd, name)
        try:
            current_info = os.fstat(current_fd)
            current_hash = hashlib.sha256(_read_all(current_fd)).hexdigest()
            if not _same_file_version(expected, current_info) or current_hash != expected_hash:
                raise PatchApplicationError("patch target content changed before replacement")
        finally:
            os.close(current_fd)
        _verify_parent_attached(root_fd, parent_components, parent_fd)
        assert_no_unsupported_metadata(parent_fd)
        os.rename(temp_name, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    except Exception:
        try:
            os.unlink(temp_name, dir_fd=parent_fd)
        except OSError:
            pass
        raise


def _ensure_same_name(parent_fd: int, name: str, expected) -> None:
    current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or
            not _same_file_version(current, expected)):
        raise PatchApplicationError("patch target changed before modification")


def _verify_parent_attached(root_fd: int, components: list[str], parent_fd: int) -> None:
    current = os.dup(root_fd)
    try:
        for component in components:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = child
        expected = os.fstat(parent_fd)
        actual = os.fstat(current)
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            raise PatchApplicationError("patch parent directory changed during application")
    except OSError as error:
        raise PatchApplicationError("patch parent directory changed during application") from error
    finally:
        os.close(current)


def _same_file_version(left, right) -> bool:
    return (left.st_dev, left.st_ino, left.st_size, left.st_mtime_ns, left.st_ctime_ns) == (
        right.st_dev, right.st_ino, right.st_size, right.st_mtime_ns, right.st_ctime_ns)


def _read_all(fd: int) -> bytes:
    chunks: list[bytes] = []
    while block := os.read(fd, 1024 * 1024):
        chunks.append(block)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]
