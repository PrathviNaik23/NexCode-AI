import json
import re
from pathlib import Path
from typing import Mapping


FRAMEWORK_PACKAGE_MAP = {
    # Python
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "streamlit": "Streamlit",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",

    # JavaScript / TypeScript
    "react": "React",
    "next": "Next.js",
    "express": "Express",
    "vue": "Vue",
    "svelte": "Svelte",
    "angular": "Angular",

    # Java
    "spring-boot": "Spring Boot",
}


def _normalize_package_name(name: str) -> str:
    """Normalize package names for case-insensitive dependency matching."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _read_package_json(project_path: Path) -> set[str]:
    """Extract declared dependencies from supported package.json sections."""

    package_file = project_path / "package.json"

    if not package_file.is_file():
        return set()

    try:
        data = json.loads(package_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return set()

    if not isinstance(data, Mapping):
        return set()

    packages: set[str] = set()
    for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        dependencies = data.get(section)
        if not isinstance(dependencies, Mapping):
            continue
        packages.update(
            name.strip()
            for name, version in dependencies.items()
            if isinstance(name, str) and name.strip() and isinstance(version, str)
        )
    return packages


def _read_python_dependencies(project_path: Path) -> set[str]:
    """Extract package names from common Python dependency files."""

    packages: set[str] = set()

    requirements_file = project_path / "requirements.txt"

    if requirements_file.is_file():
        try:
            for line in requirements_file.read_text(encoding="utf-8").splitlines():
                line = line.split("#", maxsplit=1)[0].strip()
                if not line or line.startswith(("-", "http:", "https:", "git+")):
                    continue

                # Capture the distribution name before extras, markers, or version
                # specifiers (for example, ``fastapi[standard]>=0.100``).
                match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", line)
                if match:
                    packages.add(_normalize_package_name(match.group(1)))

        except (OSError, UnicodeError):
            pass

    return packages


def detect_frameworks(project_path: str | Path) -> list[str]:
    """Detect frameworks from repository dependency files."""

    root = Path(project_path).resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Project path does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Project path is not a directory: {root}"
        )

    packages = set()

    packages.update(_read_package_json(root))
    packages.update(_read_python_dependencies(root))

    normalized_packages = {_normalize_package_name(package) for package in packages}

    detected = []

    for package, framework in FRAMEWORK_PACKAGE_MAP.items():
        if _normalize_package_name(package) in normalized_packages:
            detected.append(framework)

    return sorted(set(detected))
