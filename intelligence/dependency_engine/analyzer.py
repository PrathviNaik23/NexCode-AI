"""Classify repository imports using AST module records and local metadata."""

from __future__ import annotations

import re
import sys
import sysconfig
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from intelligence.ast_engine.models import ImportInfo, ModuleInfo

from .distribution_aliases import DISTRIBUTION_TO_IMPORT_NAMES
from .models import DependencyAnalysis, DependencyInfo, DependencyKind
from .resolver import RepositoryModuleResolver


class DependencyAnalysisError(ValueError):
    """Raised when module input cannot be analyzed as dependency data."""


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name according to common PEP 503 rules."""
    if not isinstance(name, str):
        raise TypeError("package name must be a string")
    candidate = name.strip()
    if not candidate:
        raise ValueError("package name cannot be empty")
    candidate = candidate.split("[", maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", candidate).lower()


def analyze_dependencies(
    repository_root: str | Path,
    modules: Iterable[ModuleInfo],
) -> DependencyAnalysis:
    """Classify imports in analyzed modules without importing source packages."""
    if isinstance(modules, (str, bytes)):
        raise TypeError("modules must be an iterable of ModuleInfo objects")
    try:
        module_list = list(modules)
    except TypeError as error:
        raise TypeError("modules must be an iterable of ModuleInfo objects") from error
    if any(not isinstance(module, ModuleInfo) for module in module_list):
        raise DependencyAnalysisError("modules contains a value that is not ModuleInfo")
    for module in module_list:
        if not isinstance(module.imports, list) or any(
            not isinstance(import_info, ImportInfo) for import_info in module.imports
        ):
            raise DependencyAnalysisError(
                f"module {module.module_name!r} contains malformed import information"
            )
        for import_info in module.imports:
            if (
                (import_info.module is not None and not isinstance(import_info.module, str))
                or not isinstance(import_info.relative_level, int)
                or import_info.relative_level < 0
                or not isinstance(import_info.line_number, int)
                or import_info.line_number < 1
            ):
                raise DependencyAnalysisError(
                    f"module {module.module_name!r} contains malformed import metadata"
                )

    root = Path(repository_root).expanduser().resolve()
    resolver = RepositoryModuleResolver(root)
    declared_packages = _read_declared_packages(root)
    dependencies: list[DependencyInfo] = []

    for module in sorted(module_list, key=lambda item: (item.module_name, item.relative_file_path)):
        for import_info in sorted(module.imports, key=lambda item: (item.line_number, item.module or "")):
            resolutions = resolver.resolve_all(module, import_info)
            qualified_name = resolver.qualify_import(module, import_info)
            imported_module = qualified_name or _display_import_name(import_info)

            if resolutions:
                dependencies.extend(
                    DependencyInfo(
                        source_module=module.module_name,
                        imported_module=resolution.module_name,
                        kind=DependencyKind.INTERNAL,
                        imported_names=list(resolution.imported_names),
                        relative_import_level=import_info.relative_level,
                        resolved_target_module=resolution.module_name,
                        resolved_target_file=resolution.relative_file_path,
                        line_number=import_info.line_number,
                    )
                    for resolution in resolutions
                )
                resolved_name_counts = Counter(
                    (name.name, name.alias)
                    for resolution in resolutions
                    for name in resolution.imported_names
                )
                unresolved_names = []
                for imported_name in import_info.imported_names:
                    key = (imported_name.name, imported_name.alias)
                    if resolved_name_counts[key]:
                        resolved_name_counts[key] -= 1
                    else:
                        unresolved_names.append(imported_name)
                if unresolved_names:
                    dependencies.append(
                        DependencyInfo(
                            source_module=module.module_name,
                            imported_module=imported_module,
                            kind=DependencyKind.UNRESOLVED,
                            imported_names=unresolved_names,
                            relative_import_level=import_info.relative_level,
                            resolved_target_module=None,
                            resolved_target_file=None,
                            line_number=import_info.line_number,
                        )
                    )
                continue

            kind = _classify_unresolved_target(import_info, imported_module, declared_packages)
            dependencies.append(
                DependencyInfo(
                    source_module=module.module_name,
                    imported_module=imported_module,
                    kind=kind,
                    imported_names=import_info.imported_names.copy(),
                    relative_import_level=import_info.relative_level,
                    resolved_target_module=None,
                    resolved_target_file=None,
                    line_number=import_info.line_number,
                )
            )

    dependencies.sort(
        key=lambda item: (
            item.source_module,
            item.line_number,
            item.imported_module,
            item.kind.value,
        )
    )
    return DependencyAnalysis(
        repository_root=str(root),
        dependencies=dependencies,
    )


def _display_import_name(import_info: ImportInfo) -> str:
    if import_info.module:
        return f"{'.' * import_info.relative_level}{import_info.module}"
    if import_info.imported_names:
        first_name = import_info.imported_names[0].name
        return f"{'.' * import_info.relative_level}{first_name}"
    raise DependencyAnalysisError("import record has neither a module nor imported names")


def _is_declared_external(import_info: ImportInfo, declared: set[str]) -> bool:
    candidates: set[str] = set()
    if import_info.module:
        candidates.add(import_info.module.split(".", maxsplit=1)[0])
    elif import_info.imported_names:
        candidates.add(import_info.imported_names[0].name.split(".", maxsplit=1)[0])
    declared_import_roots = _declared_import_roots(declared)
    return any(normalize_package_name(candidate) in declared_import_roots for candidate in candidates)


def _declared_import_roots(declared: set[str]) -> set[str]:
    import_roots: set[str] = set()
    for distribution in declared:
        normalized_distribution = normalize_package_name(distribution)
        import_roots.add(normalized_distribution)
        import_roots.update(
            normalize_package_name(import_name)
            for import_name in DISTRIBUTION_TO_IMPORT_NAMES.get(
                normalized_distribution, ()
            )
        )
    return import_roots


def _classify_unresolved_target(
    import_info: ImportInfo,
    imported_module: str,
    declared_packages: set[str],
) -> DependencyKind:
    if import_info.relative_level > 0:
        return DependencyKind.UNRESOLVED
    if _is_stdlib(import_info.module or imported_module):
        return DependencyKind.STDLIB
    if _is_declared_external(import_info, declared_packages):
        return DependencyKind.EXTERNAL
    return DependencyKind.UNRESOLVED


def _read_declared_packages(root: Path) -> set[str]:
    packages = _read_requirements(root / "requirements.txt")
    packages.update(_read_pyproject(root / "pyproject.toml"))
    return packages


def _read_requirements(path: Path) -> set[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeError):
        return set()

    packages: set[str] = set()
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(("#", "-", "git+", "http:", "https:")):
            continue
        line = line.split("#", maxsplit=1)[0].strip()
        # A direct reference starts with the distribution name before `` @ ``.
        match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match:
            packages.add(normalize_package_name(match.group(1)))
    return packages


def _read_pyproject(path: Path) -> set[str]:
    try:
        with path.open("rb") as pyproject_file:
            document = tomllib.load(pyproject_file)
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return set()

    if not isinstance(document, Mapping):
        return set()
    packages: set[str] = set()
    project = document.get("project")
    if isinstance(project, Mapping):
        _add_dependency_strings(packages, project.get("dependencies"))
        optional = project.get("optional-dependencies")
        if isinstance(optional, Mapping):
            for group in optional.values():
                _add_dependency_strings(packages, group)

    poetry = document.get("tool")
    if isinstance(poetry, Mapping):
        poetry = poetry.get("poetry")
        if isinstance(poetry, Mapping):
            _add_dependency_keys(packages, poetry.get("dependencies"))
            _add_dependency_keys(packages, poetry.get("dev-dependencies"))
            groups = poetry.get("group")
            if isinstance(groups, Mapping):
                for group in groups.values():
                    if isinstance(group, Mapping):
                        _add_dependency_keys(packages, group.get("dependencies"))

    dependency_groups = document.get("dependency-groups")
    if isinstance(dependency_groups, Mapping):
        for group in dependency_groups.values():
            _add_dependency_strings(packages, group)
    return packages


def _add_dependency_strings(packages: set[str], values: object) -> None:
    if not isinstance(values, list):
        return
    for value in values:
        if not isinstance(value, str):
            continue
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", value)
        if match:
            packages.add(normalize_package_name(match.group(1)))


def _add_dependency_keys(packages: set[str], values: object) -> None:
    if not isinstance(values, Mapping):
        return
    for name in values:
        if isinstance(name, str) and name.lower() != "python":
            packages.add(normalize_package_name(name))


def _is_stdlib(imported_module: str) -> bool:
    top_level = imported_module.lstrip(".").split(".", maxsplit=1)[0]
    if not top_level:
        return False
    standard_names = getattr(sys, "stdlib_module_names", None)
    if isinstance(standard_names, frozenset) and top_level in standard_names:
        return True
    if top_level in sys.builtin_module_names:
        return True
    # Compatibility fallback for runtimes without sys.stdlib_module_names.
    for key in ("stdlib", "platstdlib"):
        standard_library = sysconfig.get_path(key)
        if not standard_library:
            continue
        base = Path(standard_library)
        if (base / f"{top_level}.py").is_file() or (base / top_level / "__init__.py").is_file():
            return True
    return False
