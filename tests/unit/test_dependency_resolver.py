from pathlib import Path

import pytest

from intelligence.ast_engine.models import ImportInfo, ImportedName, ModuleInfo
from intelligence.dependency_engine.resolver import (
    RepositoryModuleResolver,
    resolve_import,
)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    files = {
        "app/__init__.py": "",
        "app/main.py": "",
        "app/services/__init__.py": "",
        "app/services/user.py": "",
        "app/models/__init__.py": "",
        "app/models/user.py": "",
        "loose.py": "",
    }
    for relative_path, content in files.items():
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return tmp_path


def module_info(
    module_name: str = "app.main", relative_file_path: str = "app/main.py"
) -> ModuleInfo:
    return ModuleInfo(relative_file_path=relative_file_path, module_name=module_name)


def imported(name: str, alias: str | None = None) -> list[ImportedName]:
    return [ImportedName(name=name, alias=alias)]


def test_simple_absolute_internal_module(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(module="app.services.user", line_number=1),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"
    assert resolved.relative_file_path == "app/services/user.py"


def test_nested_internal_module(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(module="app.models.user", line_number=1),
    )

    assert resolved is not None
    assert resolved.module_name == "app.models.user"


def test_relative_import(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(
            module="services.user", relative_level=1, line_number=1,
            imported_names=imported("User"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"


def test_parent_relative_import(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info("app.services.user", "app/services/user.py"),
        ImportInfo(
            module="models.user", relative_level=2, line_number=1,
            imported_names=imported("User"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.models.user"


def test_relative_import_from_package_init(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info("app", "app/__init__.py"),
        ImportInfo(
            module="services.user", relative_level=1, line_number=1,
            imported_names=imported("User"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"


def test_from_current_package_resolves_module_without_base_name(
    repository: Path,
) -> None:
    database = repository / "app" / "services" / "database.py"
    database.write_text("", encoding="utf-8")
    resolved = resolve_import(
        repository,
        module_info("app.services.user", "app/services/user.py"),
        ImportInfo(relative_level=1, line_number=1, imported_names=imported("database")),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.database"


def test_from_parent_package_resolves_module_without_base_name(
    repository: Path,
) -> None:
    (repository / "app" / "database.py").write_text("", encoding="utf-8")
    resolved = resolve_import(
        repository,
        module_info("app.services.user", "app/services/user.py"),
        ImportInfo(relative_level=2, line_number=1, imported_names=imported("database")),
    )

    assert resolved is not None
    assert resolved.module_name == "app.database"


def test_three_dot_import_resolves_expected_ancestor(tmp_path: Path) -> None:
    for relative in (
        "app/__init__.py",
        "app/services/__init__.py",
        "app/services/deep/__init__.py",
        "app/services/deep/user.py",
        "app/common.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    resolved = resolve_import(
        tmp_path,
        module_info("app.services.deep.user", "app/services/deep/user.py"),
        ImportInfo(
            module="common", relative_level=3, line_number=1,
            imported_names=imported("constants"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.common"


def test_package_init_resolves_as_module(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(module="app", line_number=1),
    )

    assert resolved is not None
    assert resolved.module_name == "app"
    assert resolved.relative_file_path == "app/__init__.py"


def test_module_file_resolution(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(module="loose", line_number=1),
    )

    assert resolved is not None
    assert resolved.relative_file_path == "loose.py"


def test_from_package_import_module_resolves_child(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(
            module="app.services", line_number=1,
            imported_names=imported("user"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"


def test_from_module_import_name_resolves_to_base_module(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(
            module="app.services.user", line_number=1,
            imported_names=imported("User"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"


def test_unresolved_internal_looking_import_returns_none(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(module="app.missing", line_number=1),
    )

    assert resolved is None


def test_relative_import_beyond_top_level_package_is_unresolved(repository: Path) -> None:
    resolved = resolve_import(
        repository,
        module_info("main", "loose.py"),
        ImportInfo(
            module="app.services.user", relative_level=1, line_number=1,
            imported_names=imported("User"),
        ),
    )

    assert resolved is None


def test_standard_library_and_third_party_names_are_not_internal(repository: Path) -> None:
    resolver = RepositoryModuleResolver(repository)

    stdlib = resolver.resolve(module_info(), ImportInfo(module="pathlib", line_number=1))
    third_party = resolver.resolve(
        module_info(), ImportInfo(module="requests", line_number=2)
    )

    assert stdlib is None
    assert third_party is None


def test_plain_import_package_is_not_confused_with_same_named_child(
    repository: Path,
) -> None:
    child = repository / "app" / "app.py"
    child.write_text("", encoding="utf-8")

    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(
            module="app", line_number=1,
            imported_names=imported("app", "local_app"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app"
    assert resolved.imported_names[0].alias == "local_app"


def test_resolve_multiple_imported_submodules_independently(repository: Path) -> None:
    services = repository / "services"
    services.mkdir()
    (services / "__init__.py").write_text("", encoding="utf-8")
    (services / "user.py").write_text("", encoding="utf-8")
    (services / "auth.py").write_text("", encoding="utf-8")

    resolutions = RepositoryModuleResolver(repository).resolve_all(
        module_info(),
        ImportInfo(
            module="services", line_number=1,
            imported_names=[
                ImportedName(name="user"),
                ImportedName(name="auth", alias="authentication"),
                ImportedName(name="Class"),
            ],
        ),
    )

    assert [(item.module_name, [name.name for name in item.imported_names])
            for item in resolutions] == [
        ("services.auth", ["auth"]),
        ("services.user", ["user"]),
        ("services", ["Class"]),
    ]


def test_from_package_import_multiple_names_falls_back_to_package(
    repository: Path,
) -> None:
    services = repository / "services"
    services.mkdir()
    (services / "__init__.py").write_text("", encoding="utf-8")

    resolutions = RepositoryModuleResolver(repository).resolve_all(
        module_info(),
        ImportInfo(
            module="services", line_number=1,
            imported_names=[ImportedName(name="user"), ImportedName(name="Auth")],
        ),
    )

    assert len(resolutions) == 1
    assert resolutions[0].module_name == "services"
    assert [name.name for name in resolutions[0].imported_names] == ["user", "Auth"]


def test_namespace_packages_resolve_with_python_descendant(tmp_path: Path) -> None:
    module_file = tmp_path / "namespace" / "nested" / "module.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("", encoding="utf-8")

    resolved = resolve_import(
        tmp_path,
        module_info(),
        ImportInfo(module="namespace.nested.module", line_number=1),
    )

    assert resolved is not None
    assert resolved.module_name == "namespace.nested.module"
    assert resolved.relative_file_path == "namespace/nested/module.py"


def test_empty_data_directory_is_not_treated_as_namespace_package(
    tmp_path: Path,
) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "logo.svg").write_text("<svg />", encoding="utf-8")

    resolved = resolve_import(
        tmp_path,
        module_info(),
        ImportInfo(module="assets", line_number=1),
    )

    assert resolved is None


def test_invalid_directory_component_is_not_importable(tmp_path: Path) -> None:
    module_file = tmp_path / "data-files" / "module.py"
    module_file.parent.mkdir()
    module_file.write_text("", encoding="utf-8")

    resolved = resolve_import(
        tmp_path,
        module_info(),
        ImportInfo(module="data-files.module", line_number=1),
    )

    assert resolved is None


@pytest.mark.parametrize(
    "directory",
    [".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "build", "dist", "node_modules", ".idea", ".vscode"],
)
def test_generated_and_vendor_directories_are_excluded(
    tmp_path: Path, directory: str
) -> None:
    module_file = tmp_path / directory / "hidden.py"
    module_file.parent.mkdir()
    module_file.write_text("", encoding="utf-8")

    resolved = resolve_import(
        tmp_path,
        module_info(),
        ImportInfo(module=f"{directory}.hidden", line_number=1),
    )

    assert resolved is None


def test_symlinked_module_outside_repository_is_not_indexed(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("", encoding="utf-8")
    link = tmp_path / "external.py"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    resolved = resolve_import(
        tmp_path,
        module_info(),
        ImportInfo(module="external", line_number=1),
    )

    assert resolved is None


def test_from_package_import_alias_is_preserved_on_child_resolution(
    repository: Path,
) -> None:
    resolved = resolve_import(
        repository,
        module_info(),
        ImportInfo(
            module="app.services", line_number=1,
            imported_names=imported("user", "user_service"),
        ),
    )

    assert resolved is not None
    assert resolved.module_name == "app.services.user"
    assert resolved.imported_names[0].alias == "user_service"


def test_missing_or_non_directory_root_has_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        RepositoryModuleResolver(tmp_path / "missing")
    file_path = tmp_path / "file.py"
    file_path.write_text("", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        RepositoryModuleResolver(file_path)
