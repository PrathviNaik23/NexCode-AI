import ast

import pytest

from intelligence.ast_engine.parser import SourceParseError, parse_source


def test_parse_valid_python_source_returns_module_ast() -> None:
    tree = parse_source("answer: int = 42\n")

    assert isinstance(tree, ast.Module)
    assert len(tree.body) == 1
    assert isinstance(tree.body[0], ast.AnnAssign)


def test_parse_empty_source_returns_empty_module() -> None:
    tree = parse_source("")

    assert isinstance(tree, ast.Module)
    assert tree.body == []


def test_parse_syntax_error_raises_typed_error() -> None:
    with pytest.raises(SourceParseError) as caught:
        parse_source("def broken(:\n    pass\n")

    assert caught.value.message
    assert isinstance(caught.value.__cause__, SyntaxError)


def test_parse_syntax_error_includes_location_metadata() -> None:
    with pytest.raises(SourceParseError) as caught:
        parse_source("value =\n", file_path="sample.py")

    error = caught.value
    assert error.line_number == 1
    assert error.column_offset is not None and error.column_offset > 0
    assert error.source_line == "value ="


def test_parse_unicode_source() -> None:
    tree = parse_source('message = "こんにちは 🌍"\n')

    assert isinstance(tree, ast.Module)
    assignment = tree.body[0]
    assert isinstance(assignment, ast.Assign)
    assert isinstance(assignment.value, ast.Constant)
    assert assignment.value.value == "こんにちは 🌍"


def test_parse_multiple_statements() -> None:
    tree = parse_source("first = 1\nsecond = first + 1\n")

    assert len(tree.body) == 2
    assert all(isinstance(statement, ast.Assign) for statement in tree.body)


def test_parse_error_includes_file_path() -> None:
    with pytest.raises(SourceParseError) as caught:
        parse_source("if True print('invalid')", file_path="src/example.py")

    assert caught.value.file_path == "src/example.py"
    assert "src/example.py" in str(caught.value)


def test_parse_rejects_non_string_source() -> None:
    with pytest.raises(TypeError, match="source must be a string"):
        parse_source(None)  # type: ignore[arg-type]
