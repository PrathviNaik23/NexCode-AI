from pathlib import Path

import pytest

from intelligence.ast_engine.analyzer import analyze_module as analyze_ast_module
from intelligence.ast_engine.models import ModuleInfo
from intelligence.ast_engine.parser import parse_source
from intelligence.dependency_engine.analyzer import (
    DependencyAnalysisError,
    analyze_dependencies,
    normalize_package_name,
)
from intelligence.dependency_engine.models import DependencyKind


def write_package(repository: Path) -> None:
    for relative in ("app/__init__.py", "app/services/__init__.py", "app/services/user.py"):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def analyzed_module(
    source: str, module_name: str = "app.main", relative_path: str = "app/main.py"
) -> ModuleInfo:
    tree = parse_source(source, relative_path)
    return analyze_ast_module(tree, relative_path, module_name)


def test_import_os_is_classified_as_stdlib(tmp_path: Path) -> None:
    result = analyze_dependencies(tmp_path, [analyzed_module("import os\n")])

    dependency = result.dependencies[0]
    assert dependency.imported_module == "os"
    assert dependency.kind is DependencyKind.STDLIB
    assert dependency.source_module == "app.main"


def test_declared_requests_import_is_external(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("requests\n", encoding="utf-8")

    dependency = analyze_dependencies(
        tmp_path, [analyzed_module("import requests\n")]
    ).dependencies[0]

    assert dependency.imported_module == "requests"
    assert dependency.kind is DependencyKind.EXTERNAL


def test_absolute_internal_import_is_resolved(tmp_path: Path) -> None:
    write_package(tmp_path)
    module = analyzed_module("from app.services.user import User\n")

    dependency = analyze_dependencies(tmp_path, [module]).dependencies[0]

    assert dependency.source_module == "app.main"
    assert dependency.imported_module == "app.services.user"
    assert dependency.kind is DependencyKind.INTERNAL
    assert dependency.resolved_target_module == "app.services.user"
    assert dependency.resolved_target_file == "app/services/user.py"
    assert [(name.name, name.alias) for name in dependency.imported_names] == [
        ("User", None)
    ]


def test_relative_internal_import_is_resolved(tmp_path: Path) -> None:
    write_package(tmp_path)
    module = analyzed_module("from .services.user import User\n")

    dependency = analyze_dependencies(tmp_path, [module]).dependencies[0]

    assert dependency.imported_module == "app.services.user"
    assert dependency.relative_import_level == 1
    assert dependency.kind is DependencyKind.INTERNAL


def test_unresolved_import_is_classified_and_preserved(tmp_path: Path) -> None:
    module = analyzed_module("from missing.package import Item as Alias\n")

    dependency = analyze_dependencies(tmp_path, [module]).dependencies[0]

    assert dependency.kind is DependencyKind.UNRESOLVED
    assert dependency.imported_module == "missing.package"
    assert [(name.name, name.alias) for name in dependency.imported_names] == [
        ("Item", "Alias")
    ]
    assert dependency.resolved_target_module is None


def test_valid_requirements_metadata_classifies_dependencies(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        "fastapi>=0.100\npydantic[dotenv]>=2\nrequests==2.0\n",
        encoding="utf-8",
    )
    module = analyzed_module("import fastapi\nimport pydantic\nimport requests\n")

    result = analyze_dependencies(tmp_path, [module])

    assert [dependency.kind for dependency in result.dependencies] == [
        DependencyKind.EXTERNAL,
        DependencyKind.EXTERNAL,
        DependencyKind.EXTERNAL,
    ]


def test_malformed_requirements_degrade_gracefully(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        "--index-url https://invalid.example\n-e .\n@@@\n", encoding="utf-8"
    )

    result = analyze_dependencies(tmp_path, [analyzed_module("import requests\n")])

    assert result.dependencies[0].kind is DependencyKind.UNRESOLVED


def test_valid_pyproject_dependencies_are_detected(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["FastAPI>=0.100", "pydantic"]\n'
        '[project.optional-dependencies]\ntest = ["requests[socks]"]\n',
        encoding="utf-8",
    )
    module = analyzed_module("import fastapi\nimport pydantic\nimport requests\n")

    result = analyze_dependencies(tmp_path, [module])

    assert all(item.kind is DependencyKind.EXTERNAL for item in result.dependencies)


def test_malformed_pyproject_degrades_gracefully(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project\ndependencies = [", encoding="utf-8")

    result = analyze_dependencies(tmp_path, [analyzed_module("import fastapi\n")])

    assert result.dependencies[0].kind is DependencyKind.UNRESOLVED


def test_distribution_names_are_normalized(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("Requests[socks]>=2\n", encoding="utf-8")

    result = analyze_dependencies(tmp_path, [analyzed_module("import requests\n")])

    assert normalize_package_name("requests") == normalize_package_name("Requests[socks]")
    assert result.dependencies[0].kind is DependencyKind.EXTERNAL


def test_from_package_import_module_resolves_child_module(tmp_path: Path) -> None:
    write_package(tmp_path)
    module = analyzed_module("from app.services import user\n")

    dependency = analyze_dependencies(tmp_path, [module]).dependencies[0]

    assert dependency.imported_module == "app.services.user"
    assert dependency.kind is DependencyKind.INTERNAL


def test_multiple_modules_and_dependencies_are_sorted_deterministically(
    tmp_path: Path,
) -> None:
    modules = [
        analyzed_module("import json\nimport os\n", "zeta", "zeta.py"),
        analyzed_module("import pathlib\n", "alpha", "alpha.py"),
    ]

    result = analyze_dependencies(tmp_path, modules)

    assert [(item.source_module, item.imported_module) for item in result.dependencies] == [
        ("alpha", "pathlib"),
        ("zeta", "json"),
        ("zeta", "os"),
    ]


def test_multiple_imported_modules_create_concrete_dependency_records(
    tmp_path: Path,
) -> None:
    write_package(tmp_path)
    for name in ("auth", "database"):
        (tmp_path / "app" / "services" / f"{name}.py").write_text("", encoding="utf-8")
    source = "from app.services import user, auth as authentication, UserService\n"

    result = analyze_dependencies(tmp_path, [analyzed_module(source)])

    assert [
        (item.imported_module, [(name.name, name.alias) for name in item.imported_names])
        for item in result.dependencies
    ] == [
        ("app.services", [("UserService", None)]),
        ("app.services.auth", [("auth", "authentication")]),
        ("app.services.user", [("user", None)]),
    ]
    assert all(item.kind is DependencyKind.INTERNAL for item in result.dependencies)


def test_mixed_namespace_import_keeps_unresolved_names(tmp_path: Path) -> None:
    (tmp_path / "services" / "user.py").parent.mkdir(parents=True)
    (tmp_path / "services" / "user.py").write_text("", encoding="utf-8")
    module = analyzed_module(
        "from services import user, missing_module\n", "consumer", "consumer.py"
    )

    result = analyze_dependencies(tmp_path, [module])

    assert [
        (item.imported_module, item.kind, [name.name for name in item.imported_names])
        for item in result.dependencies
    ] == [
        ("services", DependencyKind.UNRESOLVED, ["missing_module"]),
        ("services.user", DependencyKind.INTERNAL, ["user"]),
    ]


def test_plain_package_import_targets_package_not_nested_module(tmp_path: Path) -> None:
    write_package(tmp_path)
    (tmp_path / "app" / "app.py").write_text("", encoding="utf-8")

    result = analyze_dependencies(
        tmp_path, [analyzed_module("import app as application\n")]
    )

    dependency = result.dependencies[0]
    assert dependency.imported_module == "app"
    assert dependency.resolved_target_file == "app/__init__.py"
    assert dependency.imported_names[0].alias == "application"


def test_from_package_import_class_remains_dependency_on_package(
    tmp_path: Path,
) -> None:
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "__init__.py").write_text("class Class: ...\n", encoding="utf-8")

    result = analyze_dependencies(
        tmp_path, [analyzed_module("from package import Class\n")]
    )

    dependency = result.dependencies[0]
    assert dependency.imported_module == "package"
    assert dependency.kind is DependencyKind.INTERNAL
    assert dependency.imported_names[0].name == "Class"


@pytest.mark.parametrize(
    "imported_module",
    ["os", "os.path", "urllib.parse", "collections.abc", "concurrent.futures"],
)
def test_nested_standard_library_imports_are_stdlib(
    tmp_path: Path, imported_module: str
) -> None:
    dependency = analyze_dependencies(
        tmp_path,
        [analyzed_module(f"import {imported_module}\n")],
    ).dependencies[0]

    assert dependency.kind is DependencyKind.STDLIB
    assert dependency.resolved_target_module is None
    assert dependency.resolved_target_file is None


def test_repository_local_module_takes_precedence_over_stdlib_name(
    tmp_path: Path,
) -> None:
    (tmp_path / "json.py").write_text("", encoding="utf-8")

    dependency = analyze_dependencies(
        tmp_path, [analyzed_module("import json\n")]
    ).dependencies[0]

    assert dependency.kind is DependencyKind.INTERNAL
    assert dependency.resolved_target_module == "json"


@pytest.mark.parametrize(
    ("distribution", "import_name"),
    [
        ("scikit-learn", "sklearn"),
        ("opencv-python", "cv2"),
        ("opencv-contrib-python", "cv2"),
        ("Pillow", "PIL"),
        ("beautifulsoup4", "bs4"),
        ("python-dateutil", "dateutil"),
        ("PyYAML", "yaml"),
        ("psycopg2-binary", "psycopg2"),
        ("python-dotenv", "dotenv"),
        ("google-api-python-client", "googleapiclient"),
    ],
)
def test_common_distribution_import_name_aliases(
    tmp_path: Path, distribution: str, import_name: str
) -> None:
    (tmp_path / "requirements.txt").write_text(f"{distribution}\n", encoding="utf-8")

    dependency = analyze_dependencies(
        tmp_path, [analyzed_module(f"import {import_name}\n")]
    ).dependencies[0]

    assert dependency.kind is DependencyKind.EXTERNAL


def test_poetry_dependency_sections_are_recognized(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.poetry.dependencies]\npython = "^3.11"\nrequests = "^2"\n'
        '[tool.poetry.dev-dependencies]\npytest = "^8"\n'
        '[tool.poetry.group.docs.dependencies]\nsphinx = "^7"\n',
        encoding="utf-8",
    )

    result = analyze_dependencies(
        tmp_path,
        [analyzed_module("import requests\nimport pytest\nimport sphinx\n")],
    )

    assert [item.kind for item in result.dependencies] == [
        DependencyKind.EXTERNAL,
        DependencyKind.EXTERNAL,
        DependencyKind.EXTERNAL,
    ]


def test_pep_735_dependency_groups_are_recognized(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[dependency-groups]\ntest = ["pytest>=8", "httpx[http2]"]\n',
        encoding="utf-8",
    )

    result = analyze_dependencies(
        tmp_path, [analyzed_module("import pytest\nimport httpx\n")]
    )

    assert all(item.kind is DependencyKind.EXTERNAL for item in result.dependencies)


def test_duplicate_import_occurrences_keep_line_provenance(tmp_path: Path) -> None:
    result = analyze_dependencies(
        tmp_path, [analyzed_module("import os\nimport os\n")]
    )

    assert [(item.imported_module, item.line_number) for item in result.dependencies] == [
        ("os", 1),
        ("os", 2),
    ]


def test_unresolved_dependency_never_has_resolution_fields(tmp_path: Path) -> None:
    dependency = analyze_dependencies(
        tmp_path, [analyzed_module("import unknown_local_package\n")]
    ).dependencies[0]

    assert dependency.kind is DependencyKind.UNRESOLVED
    assert dependency.resolved_target_module is None
    assert dependency.resolved_target_file is None


def test_malformed_module_import_records_raise_clear_error(tmp_path: Path) -> None:
    module = analyzed_module("")
    module.imports.append("not an import")  # type: ignore[arg-type]

    try:
        analyze_dependencies(tmp_path, [module])
    except DependencyAnalysisError as error:
        assert "malformed import information" in str(error)
    else:
        raise AssertionError("malformed import records should fail")
