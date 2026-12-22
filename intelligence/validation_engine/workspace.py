"""Descriptor-relative, bounded copies of a repository tree."""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import hashlib
import os
import secrets
import stat
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

from .models import WorkspaceLimits

# No source-tree directories are excluded. Repository metadata, dependencies,
# build output, and nested directories are all copied and included in manifests.
EXCLUDED_DIRS: frozenset[str] = frozenset()
EXCLUSION_POLICY = "No repository directories are excluded from copying or manifests."
# Copies preserve ordinary owner/group/other rwx bits. Setuid, setgid and
# sticky bits are intentionally cleared; manifests retain those bits, so such
# a source tree fails source/copy equivalence instead of being validated under
# changed privilege or directory semantics. Ownership remains the current user.
COPIED_PERMISSION_MASK = 0o777


def _safe_permissions(mode: int) -> int:
    """Return ordinary rwx bits, normalizing away special permission bits."""
    return stat.S_IMODE(mode) & COPIED_PERMISSION_MASK


def _manifest_permissions(mode: int) -> int:
    """Record rwx and special bits so normalized copies fail equivalence."""
    return stat.S_IMODE(mode)


class WorkspaceError(ValueError):
    """Unsafe or over-limit source tree could not be copied."""


class WorkspaceChangedError(WorkspaceError):
    """The source tree changed while it was being copied or manifested."""


class WorkspaceMetadataError(WorkspaceChangedError):
    """ACL or extended-attribute metadata is unsupported or cannot be verified."""


class WorkspaceUnsupportedPlatformError(WorkspaceError):
    """The platform lacks the descriptor-relative primitives validation requires."""


class ExclusionError(WorkspaceError):
    """A requested directory exclusion is unsafe or does not identify a directory."""


class WorkspaceIdentityError(WorkspaceError):
    """A verified workspace path no longer names the object that was verified."""


_METADATA_LOCK = threading.Lock()
_METADATA_CACHE: dict[str, tuple[object, ...]] = {}
_MACOS_ACL_TYPE_EXTENDED = 0x00000100
_MACOS_ACL_FIRST_ENTRY = 0
_MACOS_ACL_NEXT_ENTRY = -1
# Inheritable macOS ACL entry flags from <sys/acl.h>: FILE_INHERIT (1<<5),
# DIRECTORY_INHERIT (1<<6), ONLY_INHERIT (1<<8). ACL_ENTRY_INHERITED (1<<4)
# records that an entry was inherited from above and does not propagate on its
# own without file/directory/only-inherit flags.
_MACOS_ACL_INHERITABLE_FLAGS = (1 << 5, 1 << 6, 1 << 8)


def _load_linux_flistxattr():
    """Resolve libc flistxattr on Linux when os.listxattr is unavailable."""
    candidates = [None]
    libc_name = ctypes.util.find_library("c")
    if libc_name:
        candidates.append(libc_name)
    candidates.append("libc.so.6")
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate, use_errno=True)
            flistxattr = library.flistxattr
            flistxattr.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
            flistxattr.restype = ctypes.c_ssize_t
            return library, flistxattr
        except (AttributeError, OSError):
            continue
    raise WorkspaceMetadataError("ACL and extended-attribute inspection is unavailable")


def _metadata_functions():
    """Load platform APIs needed to inspect metadata on open descriptors."""
    platform = sys.platform
    if platform != "darwin" and not platform.startswith("linux"):
        raise WorkspaceMetadataError("ACL and extended-attribute inspection is unsupported on this platform")
    if platform.startswith("linux") and hasattr(os, "listxattr"):
        return ("os_listxattr", None, None, None, None, None)
    with _METADATA_LOCK:
        cached = _METADATA_CACHE.get(platform)
        if cached is not None:
            return cached
        try:
            if platform == "darwin":
                library = ctypes.CDLL(None, use_errno=True)
                flistxattr = library.flistxattr
                flistxattr.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                flistxattr.restype = ctypes.c_ssize_t
                acl_get_fd = library.acl_get_fd_np
                acl_get_fd.argtypes = [ctypes.c_int, ctypes.c_int]
                acl_get_fd.restype = ctypes.c_void_p
                acl_free = library.acl_free
                acl_free.argtypes = [ctypes.c_void_p]
                acl_free.restype = ctypes.c_int
                acl_get_entry = library.acl_get_entry
                acl_get_entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
                acl_get_entry.restype = ctypes.c_int
                acl_get_flagset = library.acl_get_flagset_np
                acl_get_flagset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
                acl_get_flagset.restype = ctypes.c_int
                acl_get_flag = library.acl_get_flag_np
                acl_get_flag.argtypes = [ctypes.c_void_p, ctypes.c_int]
                acl_get_flag.restype = ctypes.c_int
                result = (flistxattr, acl_get_fd, acl_free, acl_get_entry, acl_get_flagset, acl_get_flag, library)
            else:
                library, flistxattr = _load_linux_flistxattr()
                result = (flistxattr, None, None, None, None, None, library)
        except (AttributeError, OSError) as error:
            raise WorkspaceMetadataError("ACL and extended-attribute inspection is unavailable") from error
        _METADATA_CACHE[platform] = result
        return result


def _macos_acl_has_inheritance(acl, acl_get_entry, acl_get_flagset, acl_get_flag) -> bool:
    """Return True if any macOS ACL entry has inheritance flags; fail closed on error."""
    if acl_get_entry is None or acl_get_flagset is None or acl_get_flag is None:
        raise WorkspaceMetadataError("ACL inheritance inspection is unavailable")
    entry = ctypes.c_void_p()
    entry_id = _MACOS_ACL_FIRST_ENTRY
    while True:
        ctypes.set_errno(0)
        rc = acl_get_entry(acl, entry_id, ctypes.byref(entry))
        if rc != 0:
            if entry_id == _MACOS_ACL_NEXT_ENTRY and ctypes.get_errno() == errno.EINVAL:
                return False
            raise WorkspaceMetadataError("ACL inheritance could not be verified")
        entry_id = _MACOS_ACL_NEXT_ENTRY
        flagset = ctypes.c_void_p()
        if acl_get_flagset(entry, ctypes.byref(flagset)) != 0:
            raise WorkspaceMetadataError("ACL inheritance could not be verified")
        for flag in _MACOS_ACL_INHERITABLE_FLAGS:
            flag_state = acl_get_flag(flagset, flag)
            if flag_state < 0:
                raise WorkspaceMetadataError("ACL inheritance could not be verified")
            if flag_state:
                return True


def _described_attributes(names: set[bytes]) -> str:
    """Return a bounded, printable list of attribute names for diagnostics."""
    printable = sorted(name.decode("utf-8", "replace") for name in names)[:8]
    return ", ".join(printable)[:256]


def _list_xattr_names(descriptor: int, flistxattr) -> set[bytes]:
    """Enumerate extended attribute names on an open file descriptor."""
    if flistxattr == "os_listxattr":
        try:
            raw_names = os.listxattr(descriptor)
        except OSError as error:
            raise WorkspaceMetadataError("extended attributes could not be inspected") from error
        attribute_names = {os.fsencode(name) for name in raw_names if name}
        if sum(len(name) + 1 for name in attribute_names) > 1_048_576:
            raise WorkspaceMetadataError("extended-attribute list exceeds inspection limit")
        return attribute_names
    attribute_names: set[bytes] = set()
    for _ in range(3):
        ctypes.set_errno(0)
        size = (flistxattr(descriptor, None, 0, 0) if sys.platform == "darwin"
                else flistxattr(descriptor, None, 0))
        if size < 0:
            raise WorkspaceMetadataError("extended attributes could not be inspected")
        if size == 0:
            return set()
        if size > 1_048_576:
            raise WorkspaceMetadataError("extended-attribute list exceeds inspection limit")
        names_buffer = ctypes.create_string_buffer(size)
        ctypes.set_errno(0)
        count = (flistxattr(descriptor, names_buffer, size, 0) if sys.platform == "darwin"
                 else flistxattr(descriptor, names_buffer, size))
        if count >= 0:
            if count:
                attribute_names = {name for name in names_buffer.raw[:count].split(b"\0") if name}
            return attribute_names
        if ctypes.get_errno() != errno.ERANGE:
            raise WorkspaceMetadataError("extended attributes could not be inspected")
    raise WorkspaceMetadataError("extended attributes changed during inspection")


def assert_no_unsupported_metadata(descriptor: int, *, inheritance_check: bool = False) -> None:
    """Reject ACLs and all xattrs until safe preservation is implemented.

    Linux POSIX ACLs (system.posix_acl_access, system.posix_acl_default) and
    file capabilities (security.capability) are exposed as extended attributes.
    macOS ACLs use the native ACL API and xattrs are enumerated separately.
    Any unsupported or inaccessible metadata inspection fails closed.
    """
    functions = _metadata_functions()
    flistxattr = functions[0]
    acl_get_fd = functions[1]
    acl_free = functions[2]
    acl_get_entry = functions[3] if len(functions) > 3 else None
    acl_get_flagset = functions[4] if len(functions) > 4 else None
    acl_get_flag = functions[5] if len(functions) > 5 else None
    if acl_get_fd is not None:
        ctypes.set_errno(0)
        acl = acl_get_fd(descriptor, _MACOS_ACL_TYPE_EXTENDED)
        if acl:
            try:
                if not inheritance_check:
                    raise WorkspaceMetadataError("repository contains an ACL")
                if _macos_acl_has_inheritance(acl, acl_get_entry, acl_get_flagset, acl_get_flag):
                    raise WorkspaceMetadataError("temporary-base ancestor has inheritable ACL metadata")
            finally:
                acl_free(acl)
        else:
            acl_errno = ctypes.get_errno()
            if acl_errno != errno.ENOENT:
                raise WorkspaceMetadataError("ACL presence could not be verified")

    attribute_names = _list_xattr_names(descriptor, flistxattr)
    if not attribute_names:
        return
    if inheritance_check:
        # macOS ACL inheritance entries were inspected above. com.apple.rootless
        # is a non-inheriting SIP marker routinely present on macOS system
        # ancestors. Other xattrs—including com.apple.macl (a TCC user-intent
        # access-grant attribute that copy_repository cannot preserve or safely
        # verify across workspaces)—are rejected everywhere, including ancestors.
        unexpected = attribute_names - ({b"com.apple.rootless"} if sys.platform == "darwin" else set())
        if unexpected:
            raise WorkspaceMetadataError(
                "temporary-base ancestor has ACL or security metadata: " + _described_attributes(unexpected))
        return

    if attribute_names:
        # Names are reported, never discarded: a SELinux label, a POSIX ACL or a
        # file capability is named so the caller can tell why validation is
        # inconclusive instead of silently validating a tree whose security
        # metadata was dropped.
        raise WorkspaceMetadataError(
            "repository contains unsupported extended attributes: " + _described_attributes(attribute_names))


class WorkspaceCleanupError(WorkspaceError):
    """Cleanup failed after a directory was created; created_name remains known."""

    def __init__(self, message: str, created_name: str):
        super().__init__(message)
        self.created_name = created_name


def require_secure_fs() -> None:
    """Fail closed unless descriptor-relative no-follow operations are available.

    An unsupported platform is distinguishable from an invalid repository so
    callers can report the platform rather than blaming the request.
    """
    if (os.name != "posix" or not hasattr(os, "O_NOFOLLOW") or
            not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NONBLOCK")):
        raise WorkspaceUnsupportedPlatformError(
            "secure descriptor-relative workspace operations are unavailable on this platform")
    required = (os.open, os.stat, os.mkdir, os.unlink, os.rename)
    if any(operation not in os.supports_dir_fd for operation in required):
        raise WorkspaceUnsupportedPlatformError(
            "secure descriptor-relative workspace operations are unavailable on this platform")


def path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def entries_differ(expected, actual) -> bool:
    """Compare recorded path, type, permissions, owner and content.

    The group is compared separately by ``ownership_classification``: an
    unprivileged copy cannot choose the group it inherits from its temporary base
    (entries created under /tmp inherit wheel on macOS, for example), so group
    equality is not a property the engine can enforce.
    """

    def projection(manifest):
        return tuple((entry[0], entry[1], entry[2], entry[3], entry[5]) for entry in manifest)

    return projection(expected) != projection(actual)


def ownership_classification(expected, *actuals) -> str:
    """Classify ownership equivalence between the source and workspace copies.

    ``"foreign"`` means a source or copy entry is owned by a user other than the
    validating user, so owner-based permissions would apply differently and
    equivalence cannot be established. ``"group"`` means every entry is owned by
    the validating user but a copy inherited a different group from its temporary
    base. ``"exact"`` means ownership was reproduced exactly.
    """
    validating_user = os.geteuid()
    group_difference = False
    for actual in actuals:
        observed = {entry[0]: entry for entry in actual}
        for entry in expected:
            copied = observed.get(entry[0])
            if copied is None:
                continue
            if entry[3] != validating_user or copied[3] != validating_user:
                return "foreign"
            if entry[4] != copied[4]:
                group_difference = True
    return "group" if group_difference else "exact"


def open_directory_fd(path: Path) -> int:
    """Open an absolute directory without following any path component."""
    require_secure_fs()
    return _open_directory(Path(path))


def open_trusted_directory_fd(path: Path) -> int:
    """Open a directory only through ancestors protected from other UIDs.

    Root-owned sticky directories such as /tmp are accepted: the sticky bit
    prevents another UID from renaming a caller-owned child. This cannot defend
    against an untrusted process running as the same UID.
    """
    require_secure_fs()
    path = Path(path)
    if not path.is_absolute():
        raise WorkspaceError("temporary base must be absolute")
    current = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check_trusted_ancestor(current)
        assert_no_unsupported_metadata(current, inheritance_check=True)
        components = path.parts[1:]
        for component in components:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            try:
                os.close(current)
            except Exception:
                os.close(child)
                raise
            current = child
            _check_trusted_ancestor(current)
            assert_no_unsupported_metadata(current, inheritance_check=True)
        # Inspect the configured base fully. Ancestor ACLs and unexpected
        # security attributes were checked for inheritance above.
        assert_no_unsupported_metadata(current)
        return current
    except Exception:
        os.close(current)
        raise


def _check_trusted_ancestor(fd: int) -> None:
    info = os.fstat(fd)
    euid = os.geteuid()
    if info.st_uid not in {0, euid}:
        raise WorkspaceError("temporary base has an untrusted directory owner")
    writable_by_others = bool(stat.S_IMODE(info.st_mode) & 0o022)
    safe_sticky = bool(info.st_mode & stat.S_ISVTX) and info.st_uid == 0
    if writable_by_others and not safe_sticky:
        raise WorkspaceError("temporary base has a directory ancestor writable by untrusted users")


def create_directory_at(parent_fd: int, prefix: str) -> tuple[str, int]:
    """Create a private unpredictable child directory relative to an open fd."""
    for _ in range(10):
        name = f"{prefix}{secrets.token_hex(16)}"
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        descriptor: int | None = None
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
            info = os.fstat(descriptor)
            if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
                raise WorkspaceError("created temporary directory has unsafe permissions")
            assert_no_unsupported_metadata(descriptor)
            return name, descriptor
        except Exception:
            close_error: OSError | None = None
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError as error:
                    close_error = error
            try:
                os.rmdir(name, dir_fd=parent_fd)
            except OSError as cleanup_error:
                raise WorkspaceCleanupError(
                    "created temporary directory could not be removed after verification failed", name
                ) from cleanup_error
            if close_error is not None:
                raise WorkspaceError("created temporary directory descriptor could not be closed") from close_error
            raise
    raise WorkspaceError("could not allocate a unique temporary directory")


def remove_tree_at(parent_fd: int, name: str) -> None:
    """Remove one child tree without following links or resolving parent paths."""
    info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    # Register each descriptor immediately and close every still-open fd on
    # every traversal/removal error. Frames remain iterative for deep trees.
    with ExitStack() as descriptors:
        root_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        descriptors.callback(os.close, root_fd)
        opened = os.fstat(root_fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise WorkspaceError("temporary workspace changed during cleanup")
        # A copied source directory may intentionally have no write bits.
        # Restore private owner access for descriptor-relative cleanup.
        os.fchmod(root_fd, 0o700)

        def names_at(fd: int) -> list[str]:
            with os.scandir(fd) as entries:
                return sorted(entry.name for entry in entries)

        stack: list[tuple[int, int, str | None, list[str], int]] = [
            (root_fd, parent_fd, name, names_at(root_fd), 0)
        ]
        while stack:
            current_fd, owner_fd, owner_name, names, index = stack[-1]
            if index < len(names):
                child_name = names[index]
                stack[-1] = (current_fd, owner_fd, owner_name, names, index + 1)
                child_info = os.stat(child_name, dir_fd=current_fd, follow_symlinks=False)
                if stat.S_ISDIR(child_info.st_mode):
                    child_fd = os.open(child_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                       dir_fd=current_fd)
                    descriptors.callback(os.close, child_fd)
                    opened_child = os.fstat(child_fd)
                    if (opened_child.st_dev, opened_child.st_ino) != (child_info.st_dev, child_info.st_ino):
                        raise WorkspaceError("temporary workspace changed during cleanup")
                    os.fchmod(child_fd, 0o700)
                    stack.append((child_fd, current_fd, child_name, names_at(child_fd), 0))
                else:
                    os.unlink(child_name, dir_fd=current_fd)
                continue
            os.rmdir(owner_name, dir_fd=owner_fd)
            stack.pop()
            # Keep callbacks registered; POSIX permits rmdir of open directories.


def build_tree_manifest(source: Path, limits: WorkspaceLimits, *,
                        source_fd: int | None = None,
                        excluded: frozenset[str] = frozenset()
                        ) -> tuple[tuple[str, str, int, int, int, str], ...]:
    """Return sorted path, type, rwx permissions, owner and file-hash records.

    Only directories named explicitly in ``excluded`` are skipped; the caller
    validates and reports them. Directory namespace snapshots are checked before
    and after each traversal, and file bytes and metadata are checked while
    hashing. Ownership is recorded so a copy that cannot reproduce the source
    owner fails equivalence instead of being reported as identical. This is not
    an atomic filesystem snapshot; callers compare source and copy manifests to
    detect observed inconsistencies.
    """
    require_secure_fs()
    root_fd = os.dup(source_fd) if source_fd is not None else _open_directory(Path(source).resolve(strict=True))
    open_fds = {root_fd}
    entries: list[tuple[str, str, int, int, int, str]] = []
    files = total_bytes = entries_total = 0
    root_info = None
    root_identity = None

    def snapshot(fd: int, *, count: bool) -> tuple[list[str], dict[str, tuple[int, int, int, int]]]:
        nonlocal entries_total
        signatures: dict[str, tuple[int, int, int, int]] = {}
        try:
            with os.scandir(fd) as iterator:
                for entry in iterator:
                    info = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                    signatures[entry.name] = (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode),
                                              _manifest_permissions(info.st_mode))
                    if count:
                        entries_total += 1
                        if entries_total > limits.max_entries:
                            raise WorkspaceError("repository exceeds configured entry limit")
        except FileNotFoundError as error:
            raise WorkspaceChangedError("repository namespace changed during manifest generation") from error
        return sorted(signatures), signatures

    # Frames are (fd, relative path, names, initial signature, index, depth).
    stack: list[tuple[int, str, list[str], dict[str, tuple[int, int, int, int]], int, int]] = []
    try:
        root_info = os.fstat(root_fd)
        assert_no_unsupported_metadata(root_fd)
        root_identity = (root_info.st_dev, root_info.st_ino, root_info.st_uid, root_info.st_gid)
        entries.append(("", "directory", _manifest_permissions(root_info.st_mode),
                        root_info.st_uid, root_info.st_gid, ""))
        names, signatures = snapshot(root_fd, count=True)
        stack.append((root_fd, "", names, signatures, 0, 0))
        while stack:
            directory_fd, relative, names, initial, index, depth = stack[-1]
            if index == len(names):
                assert_no_unsupported_metadata(directory_fd)
                _, final = snapshot(directory_fd, count=False)
                if final != initial:
                    raise WorkspaceChangedError("repository directory namespace changed during manifest generation")
                stack.pop()
                if directory_fd != root_fd:
                    os.close(directory_fd)
                    open_fds.remove(directory_fd)
                else:
                    final_info = os.fstat(root_fd)
                    if ((final_info.st_dev, final_info.st_ino, final_info.st_uid,
                         final_info.st_gid) != root_identity or
                            _manifest_permissions(final_info.st_mode) != _manifest_permissions(root_info.st_mode)):
                        raise WorkspaceChangedError("repository root permissions changed during manifest generation")
                continue
            name = names[index]
            stack[-1] = (directory_fd, relative, names, initial, index + 1, depth)
            child_relative = f"{relative}/{name}" if relative else name
            try:
                info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except FileNotFoundError as error:
                raise WorkspaceChangedError("repository entry disappeared during manifest generation") from error
            if stat.S_ISLNK(info.st_mode):
                raise WorkspaceError(f"repository contains a symbolic link: {child_relative}")
            if stat.S_ISDIR(info.st_mode):
                if child_relative in excluded:
                    # Explicitly requested exclusion: the subtree is never
                    # copied, manifested, or executed, and the report names it.
                    continue
                child_depth = depth + 1
                if child_depth > limits.max_depth:
                    raise WorkspaceError(
                        f"repository exceeds configured traversal depth at {child_relative}")
                child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
                open_fds.add(child_fd)
                child_info = os.fstat(child_fd)
                if ((child_info.st_dev, child_info.st_ino) != (info.st_dev, info.st_ino) or
                        _manifest_permissions(child_info.st_mode) != _manifest_permissions(info.st_mode)):
                    raise WorkspaceChangedError("repository directory changed during manifest generation")

                assert_no_unsupported_metadata(child_fd)
                entries.append((child_relative, "directory", _manifest_permissions(info.st_mode),
                                info.st_uid, info.st_gid, ""))
                child_names, child_signatures = snapshot(child_fd, count=True)
                stack.append((child_fd, child_relative, child_names, child_signatures, 0, child_depth))
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkspaceError(
                    f"repository contains an unsupported or hard-linked entry: {child_relative}")
            files += 1
            if files > limits.max_files or info.st_size > limits.max_file_bytes:
                raise WorkspaceError(f"repository exceeds configured file limit at {child_relative}")
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            try:
                opened = os.fstat(file_fd)
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or
                        (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino) or
                        _manifest_permissions(opened.st_mode) != _manifest_permissions(info.st_mode)):
                    raise WorkspaceChangedError("repository file changed during manifest generation")
                assert_no_unsupported_metadata(file_fd)
                digest = hashlib.sha256()
                file_bytes = 0
                while True:
                    block = os.read(file_fd, min(1024 * 1024, limits.max_file_bytes - file_bytes + 1))
                    if not block:
                        break
                    file_bytes += len(block)
                    total_bytes += len(block)
                    if file_bytes > limits.max_file_bytes or total_bytes > limits.max_total_bytes:
                        if file_bytes > opened.st_size:
                            raise WorkspaceChangedError("repository file grew during manifest generation")
                        raise WorkspaceError("repository exceeds configured byte limit")
                    digest.update(block)
                after = os.fstat(file_fd)
                assert_no_unsupported_metadata(file_fd)
                if (file_bytes != opened.st_size or
                        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns,
                         after.st_uid, after.st_gid) !=
                        (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns,
                         opened.st_uid, opened.st_gid) or
                        _manifest_permissions(after.st_mode) != _manifest_permissions(opened.st_mode)):
                    raise WorkspaceChangedError("repository file changed during manifest generation")
                entries.append((child_relative, "file", _manifest_permissions(opened.st_mode),
                                opened.st_uid, opened.st_gid, digest.hexdigest()))
            finally:
                os.close(file_fd)
        return tuple(sorted(entries))
    except OSError as error:
        if error.errno in {errno.ENOENT, errno.ENOTDIR, getattr(errno, "ESTALE", -1)}:
            raise WorkspaceChangedError("repository changed during manifest generation") from error
        raise WorkspaceError("repository could not be manifested securely") from error
    finally:
        for descriptor in open_fds:
            try:
                os.close(descriptor)
            except OSError:
                pass


def copy_repository(source: Path, destination: Path, limits: WorkspaceLimits, *,
                    destination_fd: int | None = None,
                    excluded: frozenset[str] = frozenset()) -> tuple[int, int, int]:
    """Copy regular files and detect observed namespace changes.

    This is not a consistent filesystem snapshot: that requires filesystem
    snapshot support or equivalent coordination with writers.
    """
    require_secure_fs()
    try:
        source = source.resolve(strict=True)
        destination = Path(os.path.abspath(destination))
        source_fd = _open_directory(source)
        destination_descriptor = os.dup(destination_fd) if destination_fd is not None else _open_directory(destination)
    except OSError as error:
        if "source_fd" in locals():
            os.close(source_fd)
        raise WorkspaceError("source or destination workspace is not a secure directory") from error
    files = total_bytes = entries_total = 0
    # Frames keep only one descriptor pair per depth, bounded by max_depth.
    stack: list[tuple[int, int, str, list[str], dict[str, tuple[int, int, int, int]], int, int, int]] = []

    def directory_snapshot(directory_fd: int, *, count: bool) -> tuple[list[str], dict[str, tuple[int, int, int, int]]]:
        nonlocal entries_total
        signatures: dict[str, tuple[int, int, int, int]] = {}
        try:
            with os.scandir(directory_fd) as iterator:
                for entry in iterator:
                    info = os.stat(entry.name, dir_fd=directory_fd, follow_symlinks=False)
                    signatures[entry.name] = (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode),
                                              _manifest_permissions(info.st_mode))
                    if count:
                        entries_total += 1
                        if entries_total > limits.max_entries:
                            raise WorkspaceError("repository exceeds configured entry limit")
        except FileNotFoundError as error:
            raise WorkspaceChangedError("repository namespace changed during copying") from error
        return sorted(signatures), signatures

    def push_directory(src_fd: int, dst_fd: int, depth: int, relative: str) -> None:
        try:
            assert_no_unsupported_metadata(src_fd)
            assert_no_unsupported_metadata(dst_fd)
            names, signatures = directory_snapshot(src_fd, count=True)
            directory_mode = _safe_permissions(os.fstat(src_fd).st_mode)
        except Exception:
            # Keep the descriptors in the cleanup stack if initial enumeration
            # fails, so partial destination cleanup and descriptor closure run.
            stack.append((src_fd, dst_fd, relative, [], {}, 0, depth, 0o700))
            raise
        stack.append((src_fd, dst_fd, relative, names, signatures, 0, depth, directory_mode))

    try:
        push_directory(source_fd, destination_descriptor, 0, "")
        while stack:
            src_fd, dst_fd, relative, names, original_signatures, index, depth, directory_mode = stack[-1]
            if index >= len(names):
                assert_no_unsupported_metadata(src_fd)
                assert_no_unsupported_metadata(dst_fd)
                _, final_signatures = directory_snapshot(src_fd, count=False)
                if final_signatures != original_signatures:
                    raise WorkspaceChangedError("repository directory namespace changed during copying")
                os.fchmod(dst_fd, directory_mode)
                assert_no_unsupported_metadata(src_fd)
                assert_no_unsupported_metadata(dst_fd)
                os.close(src_fd); os.close(dst_fd)
                stack.pop()
                continue
            name = names[index]
            stack[-1] = (src_fd, dst_fd, relative, names, original_signatures, index + 1, depth,
                         directory_mode)
            child_relative = f"{relative}/{name}" if relative else name
            try:
                info = os.stat(name, dir_fd=src_fd, follow_symlinks=False)
            except FileNotFoundError as error:
                raise WorkspaceChangedError("repository entry disappeared during copying") from error
            mode = info.st_mode
            if stat.S_ISLNK(mode):
                raise WorkspaceError(f"repository contains a symbolic link: {child_relative}")
            if stat.S_ISDIR(mode):
                if child_relative in excluded:
                    # Explicitly requested exclusion, validated by the caller.
                    continue
                child_depth = depth + 1
                if child_depth > limits.max_depth:
                    raise WorkspaceError(
                        f"repository exceeds configured traversal depth at {child_relative}")
                child_src = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=src_fd)
                child_dst: int | None = None
                try:
                    child_info = os.fstat(child_src)
                    if (not stat.S_ISDIR(child_info.st_mode) or
                            (child_info.st_dev, child_info.st_ino) != (info.st_dev, info.st_ino) or
                            _manifest_permissions(child_info.st_mode) != _manifest_permissions(info.st_mode)):
                        raise WorkspaceChangedError("repository directory changed during copying")
                    assert_no_unsupported_metadata(child_src)
                    os.mkdir(name, 0o700, dir_fd=dst_fd)
                    child_dst = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dst_fd)
                    assert_no_unsupported_metadata(child_dst)
                except Exception:
                    if child_dst is not None:
                        try:
                            os.close(child_dst)
                        except OSError:
                            pass
                    os.close(child_src)
                    raise
                try:
                    names, signatures = directory_snapshot(child_src, count=True)
                except Exception:
                    os.close(child_src)
                    if child_dst is not None:
                        os.close(child_dst)
                    raise
                stack.append((child_src, child_dst, child_relative, names, signatures, 0, child_depth,
                              _safe_permissions(child_info.st_mode)))
                continue
            if not stat.S_ISREG(mode):
                raise WorkspaceError(
                    f"repository contains an unsupported filesystem entry: {child_relative}")
            if info.st_nlink != 1:
                raise WorkspaceError(f"repository contains a hard-linked file: {child_relative}")
            files += 1
            if files > limits.max_files or info.st_size > limits.max_file_bytes:
                raise WorkspaceError(f"repository exceeds configured file limit at {child_relative}")
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_fd)
            try:
                opened = os.fstat(file_fd)
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or
                        (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino) or
                        _manifest_permissions(opened.st_mode) != _manifest_permissions(info.st_mode)):
                    raise WorkspaceChangedError("repository file changed during copying")
                assert_no_unsupported_metadata(file_fd)
                destination_file = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                           0o600, dir_fd=dst_fd)
                copied_file_bytes = 0
                try:
                    while True:
                        block = os.read(file_fd, min(1024 * 1024, limits.max_file_bytes - copied_file_bytes + 1))
                        if not block:
                            break
                        copied_file_bytes += len(block)
                        total_bytes += len(block)
                        if copied_file_bytes > limits.max_file_bytes or total_bytes > limits.max_total_bytes:
                            if copied_file_bytes > opened.st_size:
                                raise WorkspaceChangedError("repository file grew during copying")
                            raise WorkspaceError("repository exceeds configured byte limit")
                        _write_all(destination_file, block)
                    after = os.fstat(file_fd)
                    if (copied_file_bytes != opened.st_size or
                            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns,
                             after.st_uid, after.st_gid) !=
                        (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns,
                         opened.st_uid, opened.st_gid) or
                        _manifest_permissions(after.st_mode) != _manifest_permissions(opened.st_mode)):
                        raise WorkspaceChangedError("repository file changed during copying")
                    os.fchmod(destination_file, _safe_permissions(opened.st_mode))
                    assert_no_unsupported_metadata(file_fd)
                    assert_no_unsupported_metadata(destination_file)
                finally:
                    os.close(destination_file)
            finally:
                os.close(file_fd)
    except WorkspaceError:
        _clear_destination(destination_descriptor)
        raise
    except OSError as error:
        _clear_destination(destination_descriptor)
        if error.errno in {errno.ENOENT, errno.ENOTDIR, getattr(errno, "ESTALE", -1)}:
            raise WorkspaceChangedError("repository changed during copying") from error
        raise WorkspaceError("repository could not be copied securely") from error
    except Exception:
        _clear_destination(destination_descriptor)
        raise
    finally:
        for src_fd, dst_fd, *_ in stack:
            for descriptor in (src_fd, dst_fd):
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        # Root descriptors are closed by the frame loop on normal completion.
    return files, total_bytes, entries_total


def _clear_destination(destination_fd: int) -> None:
    """Remove partial copy contents; propagate cleanup failure to the caller."""
    os.fchmod(destination_fd, 0o700)
    with os.scandir(destination_fd) as iterator:
        names = sorted((entry.name for entry in iterator), reverse=True)
    for name in names:
        info = os.stat(name, dir_fd=destination_fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            remove_tree_at(destination_fd, name)
        else:
            os.unlink(name, dir_fd=destination_fd)


def _open_directory(path: Path) -> int:
    if not path.is_absolute():
        raise WorkspaceError("workspace paths must be absolute")
    current = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for component in path.parts[1:]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            try:
                os.close(current)
            except Exception:
                os.close(child)
                raise
            current = child
        return current
    except OSError:
        os.close(current)
        raise


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]
