import pytest

from intelligence.code_generation_engine.quality import (
    analyze_python_code,
)


def test_detects_syntax_error():
    report = analyze_python_code("def calculate(:\n    pass")

    assert not report.is_valid
    assert any(issue.code == "SYNTAX_ERROR" for issue in report.issues)


def test_detects_missing_module_docstring():
    report = analyze_python_code(
        "def calculate(a: int) -> int:\n"
        '    """Calculate a value."""\n'
        "    return a\n"
    )

    assert any(
        issue.code == "MISSING_MODULE_DOCSTRING"
        for issue in report.issues
    )


def test_detects_missing_function_docstring():
    report = analyze_python_code(
        '"""Calculator module."""\n'
        "def calculate(a: int) -> int:\n"
        "    return a\n"
    )

    assert any(
        issue.code == "MISSING_FUNCTION_DOCSTRING"
        for issue in report.issues
    )


def test_detects_missing_parameter_type_hint():
    report = analyze_python_code(
        '"""Calculator module."""\n'
        "def calculate(a, b: int) -> int:\n"
        '    """Calculate a value."""\n'
        "    return a + b\n"
    )

    assert any(
        issue.code == "MISSING_TYPE_HINT"
        and "a" in issue.message
        for issue in report.issues
    )


def test_detects_missing_return_type():
    report = analyze_python_code(
        '"""Calculator module."""\n'
        "def calculate(a: int):\n"
        '    """Calculate a value."""\n'
        "    return a\n"
    )

    assert any(
        issue.code == "MISSING_RETURN_TYPE"
        for issue in report.issues
    )


def test_detects_unused_import():
    report = analyze_python_code(
        '"""Calculator module."""\n'
        "import math\n"
        "def calculate(a: int) -> int:\n"
        '    """Calculate a value."""\n'
        "    return a\n"
    )

    assert any(
        issue.code == "UNUSED_IMPORT"
        and "math" in issue.message
        for issue in report.issues
    )


def test_does_not_flag_used_import():
    report = analyze_python_code(
        '"""Calculator module."""\n'
        "import math\n"
        "def calculate(a: float) -> float:\n"
        '    """Calculate a value."""\n'
        "    return math.sqrt(a)\n"
    )

    assert not any(
        issue.code == "UNUSED_IMPORT"
        for issue in report.issues
    )


def test_clean_code_has_no_issues():
    source = (
        '"""Calculator module."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Add two numbers."""\n'
        "    return a + b\n"
    )

    report = analyze_python_code(source)

    assert report.is_valid
    assert report.issues == ()
    assert report.error_count == 0
    assert report.warning_count == 0


def test_detects_multiple_quality_issues():
    source = (
        "import math\n"
        "def add(a, b):\n"
        "    return a + b\n"
    )

    report = analyze_python_code(source)
    codes = {issue.code for issue in report.issues}

    assert "MISSING_MODULE_DOCSTRING" in codes
    assert "UNUSED_IMPORT" in codes
    assert "MISSING_FUNCTION_DOCSTRING" in codes
    assert "MISSING_TYPE_HINT" in codes
    assert "MISSING_RETURN_TYPE" in codes


def test_rejects_non_string_source():
    with pytest.raises(TypeError, match="source must be a string"):
        analyze_python_code(None)


def test_syntax_error_is_an_error_severity():
    report = analyze_python_code("def broken(")

    assert report.error_count == 1
    assert report.warning_count == 0


def test_quality_issues_have_deterministic_order():
    source = (
        "import math\n"
        "def add(a, b):\n"
        "    return a + b\n"
    )

    first = analyze_python_code(source)
    second = analyze_python_code(source)

    assert first.issues == second.issues


def make_candidate():
    from intelligence.code_generation_engine.models import (
        CodeGenerationResult,
        GeneratedFile,
        FileChangeType,
    )

    return CodeGenerationResult(
        summary="Generate calculator modules",
        files=[
            GeneratedFile(
                file_path="app/calculator.py",
                change_type=FileChangeType.CREATE,
                content=(
                    '"""Calculator module."""\n'
                    "def add(a, b):\n"
                    "    return a + b\n"
                ),
            ),
            GeneratedFile(
                file_path="app/utils.py",
                change_type=FileChangeType.CREATE,
                content=(
                    '"""Utility module."""\n'
                    "def multiply(a: int, b: int) -> int:\n"
                    '    """Multiply two numbers."""\n'
                    "    return a * b\n"
                ),
            ),
        ],
    )


def test_analyze_candidate_quality_returns_all_files():
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    report = analyze_candidate_quality(make_candidate(), "python")

    assert len(report.files) == 2
    assert report.files[0].file_path == "app/calculator.py"
    assert report.files[1].file_path == "app/utils.py"


def test_analyze_candidate_quality_detects_issues():
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    report = analyze_candidate_quality(make_candidate(), "python")

    assert report.is_valid
    assert report.total_issues > 0
    assert report.total_warnings > 0


def test_analyze_candidate_quality_calculates_clean_candidate():
    from intelligence.code_generation_engine.models import (
        CodeGenerationResult,
        GeneratedFile,
        FileChangeType,
    )
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    candidate = CodeGenerationResult(
        summary="Clean implementation",
        files=[
            GeneratedFile(
                file_path="app/calculator.py",
                change_type=FileChangeType.CREATE,
                content=(
                    '"""Calculator module."""\n'
                    "def add(a: int, b: int) -> int:\n"
                    '    """Add two numbers."""\n'
                    "    return a + b\n"
                ),
            )
        ],
    )

    report = analyze_candidate_quality(candidate, "python")

    assert report.is_valid
    assert report.total_issues == 0
    assert report.total_errors == 0
    assert report.total_warnings == 0


def test_analyze_candidate_quality_rejects_invalid_language():
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    with pytest.raises(ValueError, match="supports Python only"):
        analyze_candidate_quality(make_candidate(), "java")


def test_analyze_candidate_quality_rejects_invalid_candidate():
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    with pytest.raises(TypeError, match="CodeGenerationResult"):
        analyze_candidate_quality({}, "python")


def test_analyze_candidate_quality_rejects_empty_language():
    from intelligence.code_generation_engine.quality import (
        analyze_candidate_quality,
    )

    with pytest.raises(ValueError, match="non-empty"):
        analyze_candidate_quality(make_candidate(), "")
