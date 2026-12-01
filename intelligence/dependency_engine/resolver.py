"""Resolve import statements to Python modules present in a repository tree."""

from __future__ import annotations

import keyword
import os
from dataclasses import dataclass
from pathlib import Path

from intelligence.ast_engine.models import ImportedName, ImportInfo, ModuleInfo


_IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".venv",
    ".vscode",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "venv",
}


@dataclass(frozen=True, slots=True)
class ModuleResolution:
    """Repository location of a resolved Python module and its import names."""

    module_name: str
    relative_file_path: str
    imported_names: tuple[ImportedName, ...] = ()


class RepositoryModuleResolver:
    """Index Python modules below a root and resolve import records against it."""

    def __init__(self, repository_root: str | Path) -> None:
        root = Path(repository_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Repository root does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Repository root is not a directory: {root}")
        self.repository_root = root
        self._module_files, self._packages = self._build_index(root)

    @staticmethod
    def _build_index(root: Path) -> tuple[dict[str, Path], set[str]]:
        module_files: dict[str, Path] = {}
        regular_packages: set[str] = set()
        for directory, directory_names, file_names in os.walk(
            root, topdown=True, followlinks=False
        ):
            current = Path(directory)
            directory_names[:] = sorted(
                name
                for name in directory_names
                if name not in _IGNORED_DIRECTORIES
                and (current / name).is_dir()
                and not (current / name).is_symlink()
                and name.isidentifier()
                and not keyword.iskeyword(name)
            )
            relative_directory = current.relative_to(root)
            for file_name in sorted(file_names):
                if not file_name.endswith(".py"):
                    continue
                file_path = current / file_name
                if file_path.is_symlink():
                    continue
                if file_name == "__init__.py":
                    parts = relative_directory.parts
                    if not _is_importable_parts(parts):
                        continue
                    module_name = ".".join(parts)
                    if module_name:
                        regular_packages.add(module_name)
                        # A package initializer takes precedence over a sibling
                        # module file with the same import name.
                        module_files[module_name] = file_path
                else:
                    stem = file_name[:-3]
                    parts = (*relative_directory.parts, stem)
                    if not stem.isidentifier() or keyword.iskeyword(stem):
                        continue
                    if not _is_importable_parts(relative_directory.parts):
                        continue
                    module_name = ".".join(parts)
                    module_files.setdefault(module_name, file_path)

        # A source module shadows a same-named namespace directory, while a
        # regular package initializer takes precedence over a sibling module.
        valid_module_files: dict[str, Path] = {}
        for module_name, file_path in module_files.items():
            parent_parts = module_name.split(".")[:-1]
            shadowed = any(
                ".".join(parent_parts[:index]) in module_files
                and ".".join(parent_parts[:index]) not in regular_packages
                for index in range(1, len(parent_parts) + 1)
            )
            if not shadowed:
                valid_module_files[module_name] = file_path

        # Namespace package directories count only when they lead to a valid
        # Python module. Data-only directories and shadowed paths stay out.
        packages = set(regular_packages)
        for module_name in valid_module_files:
            parts = module_name.split(".")
            packages.update(".".join(parts[:index]) for index in range(1, len(parts)))
        packages = {
            package
            for package in packages
            if package not in module_files or package in regular_packages
        }
        return valid_module_files, packages

    def resolve(
        self,
        source_module: ModuleInfo,
        import_info: ImportInfo,
    ) -> ModuleResolution | None:
        """Resolve the first stable target, preserving the original API."""
        resolutions = self.resolve_all(source_module, import_info)
        return resolutions[0] if resolutions else None

    def resolve_all(
        self,
        source_module: ModuleInfo,
        import_info: ImportInfo,
    ) -> list[ModuleResolution]:
        """Resolve every concrete target in an import statement.

        Child modules in ``from package import a, b`` become separate targets.
        Names without a matching child module remain attached to ``package`` as
        imported symbols, so they are never incorrectly treated as modules.
        """
        self._validate_input(source_module, import_info)
        base_name = self.qualify_import(source_module, import_info)
        if base_name is None:
            return []
        base_exists = self._is_module(base_name)
        base_can_export_names = base_name in self._module_files
        if not import_info.imported_names:
            return [self._resolution(base_name)] if base_exists else []
        if _is_plain_module_import(import_info):
            return [
                self._resolution(base_name, tuple(import_info.imported_names))
            ] if base_exists else []

        child_names: dict[str, list[ImportedName]] = {}
        remaining_names: list[ImportedName] = []
        for imported_name in import_info.imported_names:
            candidate = _append_import_name(base_name, imported_name.name)
            if imported_name.name != "*" and self._is_module(candidate):
                child_names.setdefault(candidate, []).append(imported_name)
            elif base_can_export_names or imported_name.name == "*":
                remaining_names.append(imported_name)

        resolutions = [
            self._resolution(name, tuple(names))
            for name, names in sorted(child_names.items())
        ]
        if base_can_export_names and remaining_names:
            resolutions.append(self._resolution(base_name, tuple(remaining_names)))
        if base_can_export_names and not child_names and not remaining_names:
            resolutions.append(self._resolution(base_name))
        return resolutions

    @staticmethod
    def _validate_input(source_module: ModuleInfo, import_info: ImportInfo) -> None:
        if not isinstance(source_module, ModuleInfo):
            raise TypeError("source_module must be a ModuleInfo")
        if not isinstance(import_info, ImportInfo):
            raise TypeError("import_info must be an ImportInfo")
        if not isinstance(import_info.imported_names, list) or any(
            not isinstance(name, ImportedName) for name in import_info.imported_names
        ):
            raise ValueError("import_info contains malformed imported names")

    def qualify_import(
        self,
        source_module: ModuleInfo,
        import_info: ImportInfo,
    ) -> str | None:
        """Return an absolute dotted import name, or None for invalid relatives."""
        if import_info.relative_level == 0:
            return import_info.module
        module_parts = source_module.module_name.split(".")
        is_package_file = Path(source_module.relative_file_path).name == "__init__.py"
        package_parts = module_parts if is_package_file else module_parts[:-1]
        remove_count = import_info.relative_level - 1
        if not package_parts or remove_count >= len(package_parts):
            return None
        if remove_count:
            package_parts = package_parts[:-remove_count]
        target_parts = package_parts.copy()
        if import_info.module:
            target_parts.extend(import_info.module.split("."))
        qualified = ".".join(part for part in target_parts if part)
        return qualified or None

    def _is_module(self, module_name: str) -> bool:
        return module_name in self._module_files or module_name in self._packages

    def _resolution(
        self,
        module_name: str,
        imported_names: tuple[ImportedName, ...] = (),
    ) -> ModuleResolution:
        file_path = self._module_files.get(module_name)
        if file_path is None:
            relative = Path(*module_name.split(".")).as_posix()
        else:
            relative = file_path.relative_to(self.repository_root).as_posix()
        return ModuleResolution(module_name, relative, imported_names)


def _is_importable_parts(parts: tuple[str, ...]) -> bool:
    return all(part.isidentifier() and not keyword.iskeyword(part) for part in parts)


def _append_import_name(base_name: str, imported_name: str) -> str:
    return ".".join((base_name, imported_name))


def _is_plain_module_import(import_info: ImportInfo) -> bool:
    return (
        import_info.relative_level == 0
        and import_info.module is not None
        and bool(import_info.imported_names)
        and all(name.name == import_info.module for name in import_info.imported_names)
    )


def resolve_import(
    repository_root: str | Path,
    source_module: ModuleInfo,
    import_info: ImportInfo,
) -> ModuleResolution | None:
    """Convenience resolver for a single import and repository root."""
    return RepositoryModuleResolver(repository_root).resolve(source_module, import_info)
