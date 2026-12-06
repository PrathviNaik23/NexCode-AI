"""Safe argv construction and repository path validation."""
from pathlib import Path
import os
import re

from .models import TestExecutionRequest
from intelligence.test_engine.models import TestFramework


class ExecutionError(ValueError):
    """Invalid execution request or execution infrastructure failure."""


class ProcessLaunchError(ExecutionError):
    """The validated subprocess could not be started."""


def build_execution_command(request: TestExecutionRequest) -> tuple[list[str], str]:
    """Build a deterministic argv and cwd after validating all repository paths."""
    argv, cwd, _relative = resolve_execution_target(request)
    return argv, str(cwd)


def resolve_execution_target(request: TestExecutionRequest) -> tuple[list[str], Path, str]:
    """Return argv, the resolved working directory, and its repository-relative form.

    The relative form lets a caller enter the working directory from an already
    verified descriptor instead of resolving the absolute path a second time.
    """
    if not isinstance(request, TestExecutionRequest):
        raise ExecutionError("request must be a TestExecutionRequest")
    root = Path(request.repository_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ExecutionError("repository_root must be a directory")
    cwd = (root / request.working_directory).resolve(strict=True) if request.working_directory else root
    if not _inside(cwd, root) or not cwd.is_dir():
        raise ExecutionError("working_directory must be a directory inside the repository")
    paths: list[str] = []
    for value in request.test_paths:
        raw = Path(value)
        if not raw.is_absolute() and ".." in raw.parts:
            raise ExecutionError("test path traversal is not allowed")
        try:
            candidate = raw.resolve(strict=True) if raw.is_absolute() else (root / raw).resolve(strict=True)
        except OSError as error:
            raise ExecutionError(f"test path does not exist: {value}") from error
        if not _inside(candidate, root) or not (candidate.is_file() or candidate.is_dir()):
            raise ExecutionError(f"test path must identify a file or directory inside repository: {value}")
        paths.append(candidate.relative_to(root).as_posix())
    paths = sorted(set(paths))
    if not paths:
        raise ExecutionError("at least one test path is required")
    selectors: list[tuple[str, str]] = []
    if request.test_ids:
        for test_id in request.test_ids:
            selector_path, selector_name = _parse_test_id(test_id, request.framework)
            resolved_selector = _resolve_test_path(selector_path, root)
            if not resolved_selector.is_file():
                raise ExecutionError(f"test selector must identify a file: {selector_path}")
            normalized_selector = resolved_selector.relative_to(root).as_posix()
            if not any(_selected_path_matches(path, normalized_selector, root) for path in paths):
                raise ExecutionError("test selector must identify a file selected by test_paths")
            selectors.append((normalized_selector, selector_name))
        selectors = sorted(set(selectors))
    if request.framework is TestFramework.PYTEST:
        path_args = [f"./{path}::{selector}" for path, selector in selectors] if selectors else [f"./{path}" for path in paths]
        argv = [os.sys.executable, "-m", "pytest", "-v", *path_args]
    elif request.framework is TestFramework.UNITTEST:
        if selectors:
            names = [f"{path[:-3].replace('/', '.')}.{selector}" for path, selector in selectors]
        else:
            names = [path[:-3].replace("/", ".") if path.endswith(".py") else path.replace("/", ".") for path in paths]
        if any(not part.isidentifier() for name in names for part in name.split(".")):
            raise ExecutionError("unittest paths must map to valid Python module names")
        argv = [os.sys.executable, "-m", "unittest", *names]
    else:
        raise ExecutionError("unsupported test framework")
    relative = "" if cwd == root else cwd.relative_to(root).as_posix()
    return argv, cwd, relative


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_test_path(value: str, root: Path) -> Path:
    raw = Path(value)
    if not raw.is_absolute() and ".." in raw.parts:
        raise ExecutionError("test path traversal is not allowed")
    try:
        candidate = raw.resolve(strict=True) if raw.is_absolute() else (root / raw).resolve(strict=True)
    except OSError as error:
        raise ExecutionError(f"test path does not exist: {value}") from error
    if not _inside(candidate, root) or not (candidate.is_file() or candidate.is_dir()):
        raise ExecutionError(f"test path must identify a file or directory inside repository: {value}")
    return candidate


def _selected_path_matches(selected: str, selector_file: str, root: Path) -> bool:
    selected_path = (root / selected).resolve(strict=True)
    selector_path = (root / selector_file).resolve(strict=True)
    if selected_path.is_file():
        return selected_path == selector_path
    return _inside(selector_path, selected_path)


def _parse_test_id(test_id: str, framework: TestFramework) -> tuple[str, str]:
    """Parse supported framework IDs into a repository file and narrow selector."""
    if not isinstance(test_id, str) or not test_id or "\x00" in test_id or "\n" in test_id or "\r" in test_id:
        raise ExecutionError("test ID is malformed")
    if framework is TestFramework.UNITTEST and "::" not in test_id:
        parts = test_id.split(".")
        if len(parts) < 2 or any(not part.isidentifier() for part in parts):
            raise ExecutionError("unittest test IDs must be dotted module and test names")
        if len(parts) >= 3 and parts[-2][:1].isupper():
            module_parts, selector_parts = parts[:-2], parts[-2:]
        else:
            module_parts, selector_parts = parts[:-1], parts[-1:]
        return "/".join(module_parts) + ".py", ".".join(selector_parts)
    if "::" not in test_id or (framework is TestFramework.UNITTEST and test_id.count("::") != 1):
        raise ExecutionError("test IDs must use file::test format")
    path, selector = test_id.split("::", 1)
    if not path or not selector or (framework is TestFramework.UNITTEST and "::" in selector):
        raise ExecutionError("test ID is malformed")
    if path.endswith(".py"):
        path = path[:-3]
    path_parts = Path(path).parts
    if not path or any(part in {"", "."} for part in path_parts):
        raise ExecutionError("test ID contains an invalid file path")
    selector = re.sub(r"@L[1-9][0-9]*$", "", selector)
    names = re.split(r"::|\.", selector) if framework is TestFramework.PYTEST else selector.split(".")
    identifier = r"[A-Za-z_]\w*(?:\[[^\]\x00\r\n]+\])?"
    if not names or any(not re.fullmatch(identifier, name) for name in names):
        raise ExecutionError("test ID contains an invalid selector")
    if framework is TestFramework.UNITTEST and any(not name.isidentifier() for name in names):
        raise ExecutionError("unittest selectors must use Python identifiers")
    return path + ".py", selector
