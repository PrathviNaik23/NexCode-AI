"""Trusted, descriptor-bound process launcher.

The launcher runs as a short program supplied with ``-c`` under isolated Python
(``-I -S``), so it imports no repository module, reads no repository file, and
cannot be influenced by ``PYTHONPATH``, a user site directory, or a
``sitecustomize`` module in the working tree. It receives a directory descriptor
that the caller already verified, re-checks that the descriptor still names the
expected filesystem object, enters that directory with :func:`os.fchdir`, and
replaces itself with the real test command.

No filesystem path is ever used to select the working directory on POSIX: the
descriptor is the only source of truth. A workspace path renamed after
verification therefore cannot redirect execution.

Exit code 125 is reserved for launcher refusal. A run whose launcher refuses is
reported as INCOMPLETE rather than as a test failure.
"""
from __future__ import annotations

import sys

# Refusal is signalled with a dedicated exit code so the caller never confuses a
# refused launch with a test outcome (pytest uses 1-5 for its own results).
LAUNCHER_EXIT_REFUSED = 125
LAUNCHER_REFUSAL_PREFIX = "nexcode-launcher-refused:"

# Kept as source text, not as an importable module: the launcher must remain
# independent of anything on disk, including this package.
LAUNCHER_PROGRAM = r'''
import os
import stat
import sys

REFUSED = 125
PREFIX = "nexcode-launcher-refused:"


def refuse(message):
    try:
        sys.stderr.write(PREFIX + " " + message + "\n")
        sys.stderr.flush()
    except Exception:
        pass
    sys.exit(REFUSED)


def main():
    # sys.argv is ["-c", fd, st_dev, st_ino, "--", executable, *arguments].
    if len(sys.argv) < 6 or sys.argv[4] != "--":
        refuse("launcher arguments are malformed")
    try:
        descriptor = int(sys.argv[1])
        expected = (int(sys.argv[2]), int(sys.argv[3]))
    except (TypeError, ValueError):
        refuse("launcher descriptor is malformed")
    command = sys.argv[5:]
    if not command:
        refuse("no command was supplied")
    try:
        info = os.fstat(descriptor)
    except OSError:
        refuse("descriptor could not be inspected")
    if not stat.S_ISDIR(info.st_mode):
        refuse("descriptor does not name a directory")
    if (info.st_dev, info.st_ino) != expected:
        refuse("descriptor identity changed before launch")
    try:
        os.fchdir(descriptor)
    except OSError:
        refuse("descriptor could not be entered")
    try:
        os.close(descriptor)
    except OSError:
        pass
    # Replace the interpreter: the test process is the direct child of the
    # caller and its process group and session are inherited unchanged.
    try:
        os.execvpe(command[0], command, os.environ)
    except OSError as error:
        refuse("command could not be executed: " + str(error.strerror or "error"))
    refuse("command did not execute")


if __name__ == "__main__":
    main()
'''


def launcher_argv(command: list[str], directory_fd: int, identity: tuple[int, int]) -> list[str]:
    """Return the launcher argv that will exec ``command`` inside ``directory_fd``."""
    if not command:
        raise ValueError("a command is required")
    if directory_fd < 0:
        raise ValueError("directory descriptor must be non-negative")
    if len(identity) != 2 or not all(isinstance(value, int) and value >= 0 for value in identity):
        raise ValueError("directory identity must be a (st_dev, st_ino) pair")
    return [
        sys.executable, "-I", "-S", "-c", LAUNCHER_PROGRAM,
        str(directory_fd), str(identity[0]), str(identity[1]), "--", *command,
    ]


def is_refusal(exit_code: int | None, stderr: str) -> bool:
    """Return True when a finished launch reports a launcher refusal.

    The exit code is the contract; the marker is only corroborating evidence.
    """
    return exit_code == LAUNCHER_EXIT_REFUSED or stderr.lstrip().startswith(LAUNCHER_REFUSAL_PREFIX)
