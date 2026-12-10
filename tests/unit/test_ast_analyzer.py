import ast

import pytest

from intelligence.ast_engine.analyzer import ASTAnalysisError, analyze_module
from intelligence.ast_engine.parser import parse_source


def analyze(source: str):
    return analyze_module(
        parse_source(source), relative_file_path="pkg/sample.py", module_name="pkg.sample"
    )


def test_empty_module_preserves_metadata_and_has_no_definitions() -> None:
    result = analyze("")

    assert result.relative_file_path == "pkg/sample.py"
    assert result.module_name == "pkg.sample"
    assert result.language == "python"
    assert result.imports == []
    assert result.functions == []
    assert result.classes == []


def test_single_import() -> None:
    result = analyze("import os\n")

    assert len(result.imports) == 1
    assert result.imports[0].module == "os"
    assert [(name.name, name.alias) for name in result.imports[0].imported_names] == [
        ("os", None)
    ]
    assert result.imports[0].relative_level == 0
    assert result.imports[0].line_number == 1


def test_import_aliases_and_multiple_imports() -> None:
    result = analyze("import os as operating_system, requests, json\n")

    assert [(item.module, item.imported_names[0].name, item.imported_names[0].alias)
            for item in result.imports] == [
        ("os", "os", "operating_system"),
        ("requests", "requests", None),
        ("json", "json", None),
    ]


def test_from_import_and_alias() -> None:
    result = analyze("from pathlib import Path, PurePath as P\n")

    imported = result.imports[0]
    assert imported.module == "pathlib"
    assert [(name.name, name.alias) for name in imported.imported_names] == [
        ("Path", None),
        ("PurePath", "P"),
    ]
    assert imported.relative_level == 0


@pytest.mark.parametrize(
    ("source", "module", "level", "name"),
    [
        ("from .utils import helper\n", "utils", 1, "helper"),
        ("from ..services import UserService\n", "services", 2, "UserService"),
        ("from . import helper\n", None, 1, "helper"),
    ],
)
def test_relative_imports(source: str, module: str | None, level: int, name: str) -> None:
    result = analyze(source)

    assert result.imports[0].module == module
    assert result.imports[0].relative_level == level
    assert result.imports[0].imported_names[0].name == name


def test_function_metadata_and_return_annotation() -> None:
    result = analyze("@cache\ndef calculate(value: int) -> str:\n    return str(value)\n")

    function = result.functions[0]
    assert function.name == "calculate"
    assert function.line_number == 2
    assert function.end_line_number == 3
    assert function.return_annotation == "str"
    assert function.decorators == ["cache"]
    assert function.is_async is False
    assert [(arg.name, arg.annotation, arg.kind) for arg in function.arguments] == [
        ("value", "int", "positional_or_keyword")
    ]


def test_async_function_is_marked_async() -> None:
    function = analyze("async def fetch(url):\n    return url\n").functions[0]

    assert function.name == "fetch"
    assert function.is_async is True
    assert function.line_number == 1
    assert function.end_line_number == 2


def test_argument_kinds_annotations_and_defaults() -> None:
    source = """def f(a: int = 1, b: str = "x", /, c: float = 2.0,
        *args: bytes, flag: bool, option: int = 4, **kwargs: object):
    pass
"""
    args = analyze(source).functions[0].arguments

    assert [(arg.name, arg.kind, arg.annotation, arg.has_default) for arg in args] == [
        ("a", "positional_only", "int", True),
        ("b", "positional_only", "str", True),
        ("c", "positional_or_keyword", "float", True),
        ("args", "variadic_positional", "bytes", False),
        ("flag", "keyword_only", "bool", False),
        ("option", "keyword_only", "int", True),
        ("kwargs", "variadic_keyword", "object", False),
    ]


def test_positional_only_arguments_are_classified() -> None:
    args = analyze("def f(first, second, /, third):\n    pass\n").functions[0].arguments

    assert [arg.kind for arg in args] == [
        "positional_only",
        "positional_only",
        "positional_or_keyword",
    ]


def test_varargs_kwargs_and_keyword_only_arguments() -> None:
    args = analyze("def f(*items, required, optional=None, **options):\n    pass\n").functions[0].arguments

    assert [(arg.name, arg.kind, arg.has_default) for arg in args] == [
        ("items", "variadic_positional", False),
        ("required", "keyword_only", False),
        ("optional", "keyword_only", True),
        ("options", "variadic_keyword", False),
    ]


def test_decorators_render_names_calls_and_nested_expressions() -> None:
    result = analyze(
        "@app.route('/users')\n@decorator(arg=1)\n@staticmethod\ndef endpoint():\n    pass\n"
    )

    assert result.functions[0].decorators == [
        "app.route('/users')",
        "decorator(arg=1)",
        "staticmethod",
    ]


def test_nested_and_async_nested_functions() -> None:
    result = analyze(
        "def outer():\n    def inner():\n        async def deepest():\n            pass\n"
    )

    outer = result.functions[0]
    inner = outer.nested_functions[0]
    assert inner.name == "inner"
    assert inner.is_async is False
    assert inner.nested_functions[0].name == "deepest"
    assert inner.nested_functions[0].is_async is True


def test_functions_nested_in_control_flow_are_preserved() -> None:
    result = analyze("def outer():\n    if True:\n        def inner():\n            pass\n")

    assert [function.name for function in result.functions[0].nested_functions] == ["inner"]


def test_simple_class_metadata() -> None:
    result = analyze("@dataclass\nclass User:\n    pass\n")

    cls = result.classes[0]
    assert cls.name == "User"
    assert cls.line_number == 2
    assert cls.end_line_number == 3
    assert cls.base_classes == []
    assert cls.decorators == ["dataclass"]
    assert cls.methods == []


def test_class_inheritance_and_complex_base_expressions() -> None:
    cls = analyze("class Admin(User, models.BaseModel, Generic[T]):\n    pass\n").classes[0]

    assert cls.base_classes == ["User", "models.BaseModel", "Generic[T]"]


def test_class_methods_and_nested_function_in_method() -> None:
    cls = analyze(
        "class User:\n    @classmethod\n    def create(cls, name: str):\n"
        "        def normalize():\n            return name.lower()\n"
    ).classes[0]

    method = cls.methods[0]
    assert method.name == "create"
    assert method.decorators == ["classmethod"]
    assert method.arguments[0].name == "cls"
    assert method.nested_functions[0].name == "normalize"


def test_nested_classes_and_methods_are_preserved() -> None:
    outer = analyze(
        "class User:\n    class Settings:\n        def load(self):\n            pass\n"
    ).classes[0]

    nested = outer.nested_classes[0]
    assert nested.name == "Settings"
    assert nested.methods[0].name == "load"
    assert nested.methods[0].arguments[0].name == "self"


def test_complex_annotations_are_rendered_without_execution() -> None:
    function = analyze(
        "def convert(value: dict[str, list[tuple[int, ...]]]) -> 'Result | None':\n"
        "    pass\n"
    ).functions[0]

    assert function.arguments[0].annotation == "dict[str, list[tuple[int, ...]]]"
    assert function.return_annotation == "'Result | None'"


def test_multiple_top_level_definitions_keep_source_order() -> None:
    result = analyze(
        "import os\ndef first():\n    pass\nclass Item:\n    pass\n"
        "async def last():\n    pass\n"
    )

    assert [item.name for item in result.functions] == ["first", "last"]
    assert [item.name for item in result.classes] == ["Item"]
    assert [item.module for item in result.imports] == ["os"]


def test_non_module_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="module must be an ast.Module"):
        analyze_module(ast.Expression(body=ast.Constant(value=1)), "x.py", "x")  # type: ignore[arg-type]


def test_malformed_function_node_raises_analyzer_error() -> None:
    malformed_function = ast.FunctionDef(
        name="",
        args=ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
        ),
        body=[],
        decorator_list=[],
    )
    malformed = ast.Module(body=[malformed_function], type_ignores=[])

    with pytest.raises(ASTAnalysisError, match="function name"):
        analyze_module(malformed, "x.py", "x")


def test_top_level_function_call_reference() -> None:
    result = analyze(
        "def calculate():\n"
        "    validate()\n"
        "\ndef validate():\n"
        "    pass\n"
    )

    assert len(result.call_references) == 1

    reference = result.call_references[0]
    assert reference.source_module == "pkg.sample"
    assert reference.caller == "calculate"
    assert reference.target == "validate"
    assert reference.line_number == 2
    assert reference.kind == "name_call"


def test_class_method_call_reference() -> None:
    result = analyze(
        "class UserService:\n"
        "    def create(self):\n"
        "        self.validate()\n"
        "\n"
        "    def validate(self):\n"
        "        pass\n"
    )

    assert len(result.call_references) == 1

    reference = result.call_references[0]
    assert reference.caller == "UserService.create"
    assert reference.target == "self.validate"
    assert reference.line_number == 3
    assert reference.kind == "attribute_call"


def test_nested_function_call_reference() -> None:
    result = analyze(
        "def outer():\n"
        "    def inner():\n"
        "        validate()\n"
        "    inner()\n"
    )

    references = result.call_references

    assert sorted(
        (ref.caller, ref.target, ref.line_number)
        for ref in references
        if ref.line_number is not None
    ) == [
        ("outer", "inner", 4),
        ("outer.inner", "validate", 3),
    ]


def test_nested_class_method_call_reference() -> None:
    result = analyze(
        "class User:\n"
        "    class Settings:\n"
        "        def load(self):\n"
        "            validate()\n"
    )

    assert len(result.call_references) == 1

    reference = result.call_references[0]
    assert reference.caller == "User.Settings.load"
    assert reference.target == "validate"
    assert reference.line_number == 4
    assert reference.kind == "name_call"


def test_async_function_call_reference() -> None:
    result = analyze(
        "async def fetch_data():\n"
        "    await load_data()\n"
    )

    assert len(result.call_references) == 1

    reference = result.call_references[0]
    assert reference.caller == "fetch_data"
    assert reference.target == "load_data"
    assert reference.line_number == 2
    assert reference.kind == "name_call"


def test_function_call_references_preserve_distinct_calls() -> None:
    result = analyze(
        "def process():\n"
        "    validate()\n"
        "    validate()\n"
    )

    references = result.call_references

    assert len(references) == 2
    assert [
        (ref.caller, ref.target, ref.line_number)
        for ref in references
    ] == [
        ("process", "validate", 2),
        ("process", "validate", 3),
    ]


def test_nested_function_calls_are_not_collected_twice() -> None:
    result = analyze(
        "def outer():\n"
        "    def inner():\n"
        "        validate()\n"
    )

    references = result.call_references

    assert len(references) == 1
    assert references[0].caller == "outer.inner"
    assert references[0].target == "validate"
    assert references[0].line_number == 3
